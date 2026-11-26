import json
import os
from dataclasses import asdict
from glob import glob

import cv2
import numpy as np
import pandas as pd
import pyproj
from shapely import wkt
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform
from tqdm.auto import tqdm


def make_patches(
    sheet_dir: str,
    patch_dir: str,
    patch_size: int = 1024,
    overlap: float = 0.25,
    sheet_ext: str = "jpg",
    output_format: str = "jpg",
    skip_existing: bool = True,
) -> int:
    """
    Write patches in the format: ``patch-{x}-{y}-{max_x}-{max_y}-#{sheet}#.{ext}``.

    This is an optimized version of the MapReader make_patches function.
    """
    if skip_existing and os.path.isdir(patch_dir) and os.listdir(patch_dir):
        print(f"Patches already present in {patch_dir}")
        return 0

    os.makedirs(patch_dir, exist_ok=True)
    step = patch_size - int(patch_size * overlap)
    if step <= 0:
        raise ValueError(
            f"Overlap {overlap} leaves a non-positive step for patch size {patch_size}"
        )

    files = glob(os.path.join(sheet_dir, f"**/*.{sheet_ext}"), recursive=True)
    written = 0
    for img_path in tqdm(files, desc="Making patches"):
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"[WARN] Failed to read {img_path}, skipping.")
            continue
        height, width = image.shape[:2]
        for x in range(0, width, step):
            for y in range(0, height, step):
                max_x = min(x + patch_size, width)
                max_y = min(y + patch_size, height)
                patch = image[y:max_y, x:max_x]
                pad_bottom = patch_size - patch.shape[0]
                pad_right = patch_size - patch.shape[1]
                if pad_bottom > 0 or pad_right > 0:
                    patch = cv2.copyMakeBorder(
                        patch,
                        top=0,
                        bottom=pad_bottom,
                        left=0,
                        right=pad_right,
                        borderType=cv2.BORDER_CONSTANT,
                        value=0,
                    )
                filename = f"patch-{x}-{y}-{max_x}-{max_y}-#{img_name}#.{output_format}"
                cv2.imwrite(os.path.join(patch_dir, filename), patch)
                written += 1
    return written


def predictions_to_dataframe(predictions: dict) -> pd.DataFrame:
    """
    Convert MapReaderpredictions to a pandas DataFrame.
    A single ``crs`` value yields a GeoDataFrame.
    """
    if not predictions:
        return pd.DataFrame()
    rows = []
    for image_id, records in predictions.items():
        for record in records:
            rows.append({"image_id": image_id, **asdict(record)})
    frame = pd.DataFrame(rows)
    frame.dropna(axis=1, inplace=True)
    if "crs" in frame.columns:
        if frame["crs"].nunique() != 1:
            raise ValueError("Multiple CRS found in predictions.")
        import geopandas as gpd

        crs = frame["crs"].iat[0]
        frame = gpd.GeoDataFrame(frame, geometry="geometry", crs=crs)
    return frame


def write_pixel_geojson(frame: pd.DataFrame, output_dir: str) -> None:
    """
    Save pixel coordinate predictions as GeoJSON.

    ``pixel_geometry`` and ``pixel_line`` are shapely geometries or WKT strings.
    """
    os.makedirs(output_dir, exist_ok=True)
    if frame.empty:
        return
    for image_id, group in frame.groupby("image_id"):
        features = []
        for _, row in group.iterrows():
            polygon = row["pixel_geometry"]
            line = row["pixel_line"]
            if isinstance(polygon, str):
                polygon = wkt.loads(polygon)
            if isinstance(line, str):
                line = wkt.loads(line)
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(polygon),
                    "properties": {
                        "score": row["score"],
                        "text": row["text"],
                        "pixel_line": mapping(line),
                    },
                }
            )
        document = {"type": "FeatureCollection", "name": image_id, "features": features}
        path = os.path.join(output_dir, f"{image_id}.geojson")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(document, handle)


def _as_geometry(value):
    if isinstance(value, BaseGeometry):
        return value
    return wkt.loads(value)


def resolve_raster_path(raster_dir, image_id):
    """
    Resolve the raster path for a given image ID.
    """
    for extension in (".tif", ".tiff", ".jpg", ".jpeg", ".png"):
        path = os.path.join(raster_dir, f"{image_id}{extension}")
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"No raster for {image_id} in {raster_dir} (.tif, .tiff, .jpg, .jpeg, .png)"
    )


def make_pixel_to_map_transformer(raster_path, src_crs=None):
    """
    Pixel (column, row) to map coordinates, plus the CRS of those coordinates.

    The returned function is the shapely ``transform`` callback. The
    geotransform always comes from the file. ``src_crs`` replaces the CRS
    stored on that file (EPSG code, PROJ string, or WKT). Leave it unset to
    use the file CRS, which is ``None`` when the file has no spatial reference.
    """
    import rasterio

    with rasterio.open(raster_path) as dataset:
        affine = dataset.transform
        crs = dataset.crs
    if src_crs is not None:
        crs = pyproj.CRS.from_user_input(src_crs)
    if crs is None and affine.is_identity:
        raise RuntimeError(
            f"No geotransform on {raster_path}. Use a GeoTIFF, or a GDAL .aux.xml sidecar beside the image."
        )

    # Affine 3 rejects ``affine * (x, y)`` when Shapely passes coordinate
    # sequences (``tuple * Affine``). Apply the six coefficients instead.
    # x' = a*x + b*y + c, y' = d*x + e*y + f.
    a, b, c, d, e, f = affine.a, affine.b, affine.c, affine.d, affine.e, affine.f

    def _px_to_map(x, y, z=None):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        map_x = a * x + b * y + c
        map_y = d * x + e * y + f
        if z is None:
            return map_x, map_y
        return map_x, map_y, z

    return _px_to_map, crs


def _wants_wgs84(raster_dir, output_dir, to_wgs84):
    if to_wgs84 is not None:
        return bool(to_wgs84)
    haystack = f"{raster_dir} {output_dir}".lower()
    return "wgs84" in haystack


def georeference_predictions(
    frame, raster_dir, output_dir, to_wgs84=None, src_crs=None
):
    """Write one GeoJSON per sheet in map coordinates.

    ``frame`` needs ``image_id``, ``text``, ``score``, ``pixel_geometry``, and
    ``pixel_line``. Geometries may be shapely objects or WKT.

    ``src_crs`` is the CRS of the geotransform when the file records the wrong
    one. It is an EPSG code, a PROJ string, or a WKT.

    ``to_wgs84`` reprojects from that CRS to EPSG:4326. Leave it unset and the
    output is WGS84 when ``wgs84`` appears in ``raster_dir`` or ``output_dir``.
    The feature geometry is the polygon in that final CRS.
    """
    os.makedirs(output_dir, exist_ok=True)
    if frame.empty:
        return
    reproject = _wants_wgs84(raster_dir, output_dir, to_wgs84)

    for image_id, group in tqdm(frame.groupby("image_id"), desc="georeference"):
        raster_path = resolve_raster_path(raster_dir, image_id)
        px_to_map, crs = make_pixel_to_map_transformer(raster_path, src_crs=src_crs)

        map_to_wgs84 = None
        if reproject:
            if crs is None:
                raise RuntimeError(
                    f"Cannot reproject {raster_path}: the raster has no CRS"
                )
            map_to_wgs84 = pyproj.Transformer.from_crs(
                crs, "EPSG:4326", always_xy=True
            ).transform

        features = []
        for _, row in group.iterrows():
            pixel_poly = _as_geometry(row["pixel_geometry"])
            pixel_line = _as_geometry(row["pixel_line"])
            map_poly = transform(px_to_map, pixel_poly)
            map_line = transform(px_to_map, pixel_line)
            if map_to_wgs84 is not None:
                final_geom = transform(map_to_wgs84, map_poly)
                final_line = transform(map_to_wgs84, map_line)
            else:
                final_geom = map_poly
                final_line = map_line

            score = row["score"]
            text = row["text"]
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(final_geom),
                    "properties": {
                        "score": None if pd.isna(score) else float(score),
                        "text": None if pd.isna(text) else str(text),
                        "pixel_geometry": mapping(pixel_poly),
                        "pixel_line": mapping(pixel_line),
                        "map_geometry": mapping(map_poly),
                        "map_line": mapping(map_line),
                        "wgs84_line": mapping(final_line)
                        if map_to_wgs84 is not None
                        else None,
                    },
                }
            )

        document = {"type": "FeatureCollection", "name": image_id, "features": features}
        path = os.path.join(output_dir, f"{image_id}.geojson")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
