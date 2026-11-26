from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import numpy as np
import requests
from PIL import Image
from shapely.ops import transform
from tqdm.auto import tqdm

from artemis.utils import _as_geometry

_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = "maptext-torch/iiif"
_SOURCES_NAME = "iiif_sources.json"
_ALLMAPS_ANNOTATIONS = "https://annotations.allmaps.org/"


def make_iiif_patches(
    sources: str | list[str],
    patch_dir: str | Path,
    patch_size: int = 1024,
    overlap: float = 0.25,
    output_format: str = "jpg",
    skip_existing: bool = True,
) -> int:
    """Download IIIF regions and write one patch file per region.

    ``sources`` is an image-service URL, an ``info.json`` URL, an IIIF image
    request URL, a Presentation manifest URL, or a list of those. A manifest
    is expanded to the painting image service on each canvas.

    Border patches are padded to ``patch_size`` on the bottom and right, and
    the filename records the unpadded edge, matching
    :func:`artemis.utils.make_patches`. Returns how many new
    files were written.

    A ``iiif_sources.json`` file in ``patch_dir`` records each image id, its
    service URL, and its pixel size, for :func:`georeference_allmaps`.
    """
    if isinstance(sources, str):
        sources = [sources]
    step = patch_size - int(patch_size * overlap)
    if step <= 0:
        raise ValueError(
            f"Overlap {overlap} leaves a non-positive step for patch size {patch_size}"
        )

    patch_dir = Path(patch_dir)
    patch_dir.mkdir(parents=True, exist_ok=True)
    catalog = _read_sources(patch_dir)
    images = []
    for source in sources:
        images.extend(_images_from_source(source))

    written = 0
    considered = 0
    for image in images:
        image_id = _unique_image_id(image["service"], catalog)
        catalog[image_id] = {
            "service": image["service"],
            "width": image["width"],
            "height": image["height"],
            "version": image["version"],
        }
        windows = _windows(image["width"], image["height"], patch_size, step)
        for x, y, max_x, max_y in tqdm(
            windows, desc=f"IIIF patches {image_id}", leave=False
        ):
            considered += 1
            filename = f"patch-{x}-{y}-{max_x}-{max_y}-#{image_id}#.{output_format}"
            path = patch_dir / filename
            if skip_existing and path.is_file():
                continue
            region = _download_region(image, x, y, max_x - x, max_y - y)
            if region.size != (patch_size, patch_size):
                canvas = Image.new("RGB", (patch_size, patch_size))
                canvas.paste(region, (0, 0))
                region = canvas
            region.save(path, quality=95)
            written += 1

    _write_sources(patch_dir, catalog)
    print(f"New IIIF patches written: {written}")
    return written


def georeference_allmaps(
    frame,
    annotations: str | Path | dict | list | None,
    output_dir: str | Path,
    sources: str | Path | dict | None = None,
) -> None:
    """Write one WGS84 GeoJSON per sheet from Allmaps ground control points.

    ``annotations`` is an Allmaps georeference annotation, an annotation page
    from :func:`fetch_allmaps_annotations`, a manifest that carries those
    annotations, a path or URL to any of those, or a list. Leave it unset to
    do nothing.

    ``sources`` is the ``iiif_sources.json`` written by :func:`make_iiif_patches`
    (or the directory that contains it). It matches a sheet's image id to the
    IIIF service URL named in the annotation. A single annotation is used for
    a single sheet even when the ids differ.

    Ground control points are handed to a GDAL GCP transformer. The annotation's
    transformation selects ``GCP_TPS`` or ``GCP_POLYNOMIAL`` of order 1, 2, or
    3. Coordinates in the annotation are longitude, latitude.
    """
    import pandas as pd
    from shapely.geometry import mapping

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if annotations is None or frame is None or frame.empty:
        return

    found = _georef_annotations(annotations)
    if not found:
        raise ValueError(f"No georeference annotations found in {annotations}")
    catalog = _coerce_sources(sources)

    for image_id, group in frame.groupby("image_id"):
        annotation = _match_annotation(str(image_id), found, catalog)
        if annotation is None:
            print(f"[WARN] No Allmaps annotation for {image_id}; skipping.")
            continue
        pixel_to_geo = _gdal_pixel_to_geo(annotation, catalog.get(str(image_id)))
        features = []
        for _, row in group.iterrows():
            pixel_poly = _as_geometry(row["pixel_geometry"])
            pixel_line = _as_geometry(row["pixel_line"])
            geo_poly = transform(pixel_to_geo, pixel_poly)
            geo_line = transform(pixel_to_geo, pixel_line)
            score = row["score"]
            text = row["text"]
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(geo_poly),
                    "properties": {
                        "score": None if pd.isna(score) else float(score),
                        "text": None if pd.isna(text) else str(text),
                        "pixel_geometry": mapping(pixel_poly),
                        "pixel_line": mapping(pixel_line),
                        "wgs84_line": mapping(geo_line),
                    },
                }
            )
        document = {
            "type": "FeatureCollection",
            "name": str(image_id),
            "features": features,
        }
        path = output_dir / f"{image_id}.geojson"
        path.write_text(json.dumps(document), encoding="utf-8")
        print(path)


def fetch_allmaps_annotations(iiif_url: str) -> dict | None:
    """Georeference annotations from the Allmaps API for an IIIF URL.

    ``iiif_url`` is a manifest, canvas, or image-service URL. The response is
    an AnnotationPage, the same document opened by
    ``https://viewer.allmaps.org/?url=``. ``None`` when Allmaps has no map
    for that URL.
    """
    url = f"{_ALLMAPS_ANNOTATIONS}?url={quote(iiif_url, safe='')}"
    response = _SESSION.get(url, timeout=60, headers={"Accept": "application/json"})
    if response.status_code == 404:
        print(f"No Allmaps annotations for {iiif_url}")
        return None
    response.raise_for_status()
    payload = response.json()
    items = payload.get("items") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get("type") != "AnnotationPage"
        or not items
    ):
        print(f"No Allmaps annotations for {iiif_url}")
        return None
    print(f"{len(items)} Allmaps annotations for {iiif_url}")
    return payload


def fetch_iiif_image(service: str, width: int, height: int) -> np.ndarray:
    """Download a full IIIF image at ``width`` x ``height`` and return it as BGR.

    The request asks for that exact size. The returned array is whatever the
    server sent, so a caller that draws full-resolution pixel coordinates
    should scale them when ``array.shape`` differs from ``height, width``.
    """
    from io import BytesIO

    from piffle.image import IIIFImageClient

    service = service.rstrip("/")
    client = IIIFImageClient.init_from_url(f"{service}/info.json")
    url = str(client.size(width=width, height=height))
    response = _SESSION.get(url, timeout=180)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")
    return np.asarray(image)[:, :, ::-1].copy()


def scale_pixel_geojson(geojson: dict, scale_x: float, scale_y: float) -> dict:
    """Scale pixel coordinates so they match an image of a different size."""

    def scale_coords(coords):
        if coords and isinstance(coords[0], (int, float)):
            return [coords[0] * scale_x, coords[1] * scale_y, *coords[2:]]
        return [scale_coords(part) for part in coords]

    scaled = json.loads(json.dumps(geojson))
    for feature in scaled.get("features") or []:
        geometry = feature.get("geometry")
        if geometry and geometry.get("coordinates") is not None:
            geometry["coordinates"] = scale_coords(geometry["coordinates"])
    return scaled


def _images_from_source(source: str) -> list[dict]:
    kind, payload = _fetch_json(source)
    if kind == "presentation":
        from piffle.load_iiif import load_iiif_presentation

        presentation = load_iiif_presentation(source, "infer")
        endpoints = []
        _painting_endpoints(presentation, endpoints)
        if not endpoints:
            raise ValueError(f"No painting images found in {source}")
        images = []
        for endpoint in dict.fromkeys(endpoints):
            images.append(_image_from_endpoint(endpoint))
        return images
    if kind == "info":
        return [_image_from_info(payload, source)]
    return [_image_from_endpoint(source)]


def _image_from_endpoint(endpoint: str) -> dict:
    from piffle.image import IIIFImageClient

    endpoint = endpoint.rstrip("/")
    if endpoint.endswith("info.json") or _looks_like_image_request(endpoint):
        info_url = IIIFImageClient.init_from_url(endpoint).info()
    else:
        info_url = endpoint + "/info.json"
    _kind, payload = _fetch_json(info_url)
    if "width" not in payload:
        raise ValueError(f"No IIIF image information at {info_url}")
    return _image_from_info(payload, info_url)


def _image_from_info(info: dict, info_url: str) -> dict:
    context = str(info.get("@context") or info.get("context") or "")
    version = 3 if "/image/3" in context else 2
    service = (
        info.get("id") or info.get("@id") or info_url[: -len("info.json")].rstrip("/")
    )
    service = str(service).rstrip("/")
    return {
        "service": service,
        "width": int(info["width"]),
        "height": int(info["height"]),
        "version": version,
    }


def _fetch_json(url: str) -> tuple[str, dict]:
    """Return ``("presentation"|"info"|"other", payload)`` for a URL.

    An image request is ``("other", {})`` and is not downloaded here.
    """
    if _looks_like_image_request(url):
        return "other", {}
    response = _SESSION.get(url, timeout=60, headers={"Accept": "application/json"})
    response.raise_for_status()
    content_type = response.headers.get("content-type", "")
    if "json" not in content_type and not url.rstrip("/").endswith(".json"):
        return "other", {}
    payload = response.json()
    if not isinstance(payload, dict):
        return "other", {}
    declared = str(payload.get("type") or payload.get("@type") or "")
    if any(name in declared for name in ("Manifest", "Collection", "Canvas")):
        return "presentation", payload
    if "width" in payload and "height" in payload:
        return "info", payload
    return "other", payload


def _looks_like_image_request(url: str) -> bool:
    path = urlparse(url).path
    return bool(re.search(r"/full/|/max/|/\d+,\d+,\d+,\d+/", path)) and path.endswith(
        (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".gif")
    )


def _painting_endpoints(obj, found: list[str]) -> None:
    from piffle.iiif_dataclasses.presentation2 import Annotation2

    if isinstance(obj, Annotation2):
        endpoint = _endpoint_from_body(getattr(obj, "resource", None))
        if endpoint:
            found.append(endpoint)
        return
    if getattr(obj, "motivation", None) == "painting":
        endpoint = _endpoint_from_body(getattr(obj, "body", None))
        if endpoint:
            found.append(endpoint)
        return
    for name in ("items", "images", "sequences", "canvases", "manifests"):
        children = getattr(obj, name, None)
        if not isinstance(children, list):
            continue
        for child in children:
            if isinstance(child, dict):
                child_id = child.get("id") or child.get("@id")
                child_type = str(child.get("type") or child.get("@type") or "")
                if child_id and "Manifest" in child_type:
                    nested = _images_from_source(child_id)
                    found.extend(image["service"] for image in nested)
                    continue
            _painting_endpoints(child, found)


def _endpoint_from_body(body) -> str | None:
    if body is None:
        return None
    if isinstance(body, list):
        for item in body:
            found = _endpoint_from_body(item)
            if found:
                return found
        return None
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        return None
    services = _string_ids(body.get("service"))
    for service in services:
        if not _looks_like_image_request(service) and not service.endswith("info.json"):
            return service
    for key in ("id", "@id"):
        value = body.get(key)
        if isinstance(value, str):
            return value
    return services[0] if services else None


def _string_ids(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        found = []
        for key in ("id", "@id"):
            if isinstance(value.get(key), str):
                found.append(value[key])
        if "service" in value:
            found.extend(_string_ids(value["service"]))
        return found
    if isinstance(value, list):
        found = []
        for item in value:
            found.extend(_string_ids(item))
        return found
    return []


def _windows(width: int, height: int, patch_size: int, step: int):
    windows = []
    for x in range(0, width, step):
        for y in range(0, height, step):
            windows.append(
                (x, y, min(x + patch_size, width), min(y + patch_size, height))
            )
    return windows


def _download_region(
    image: dict, x: int, y: int, width: int, height: int
) -> Image.Image:
    """Fetch one region and require the server to return it at that size.

    The IIIF size parameter is ``width,height``, so the response is the patch
    itself rather than a size the server chooses with ``full`` or ``max``.
    """
    from io import BytesIO

    from piffle.image import IIIFImageClient

    service = image["service"].rstrip("/")
    client = IIIFImageClient.init_from_url(f"{service}/info.json")
    request = client.region(x=x, y=y, width=width, height=height)
    request = request.size(width=width, height=height)
    url = str(request)
    response = _SESSION.get(url, timeout=120)
    response.raise_for_status()
    region = Image.open(BytesIO(response.content)).convert("RGB")
    if region.size != (width, height):
        raise RuntimeError(
            f"IIIF server returned {region.size[0]}x{region.size[1]} "
            f"for a {width}x{height} region of {service} ({url}). "
            "The pixels are scaled, so they cannot be stitched back onto the sheet."
        )
    return region


def _unique_image_id(service: str, catalog: dict) -> str:
    for image_id, info in catalog.items():
        if info.get("service") == service.rstrip("/"):
            return image_id
    base = _stem(service)
    image_id = base
    suffix = 2
    while image_id in catalog and catalog[image_id].get("service") != service.rstrip(
        "/"
    ):
        image_id = f"{base}_{suffix}"
        suffix += 1
    return image_id


def _stem(url: str) -> str:
    path = unquote(urlparse(url).path).rstrip("/")
    name = path.split("/")[-1]
    if name == "info.json" and "/" in path:
        name = path.split("/")[-2]
    name = re.sub(r"[^\w.\-]+", "_", name).strip("._")
    return name or "image"


def _read_sources(patch_dir: Path) -> dict:
    path = patch_dir / _SOURCES_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_sources(patch_dir: Path, catalog: dict) -> None:
    path = patch_dir / _SOURCES_NAME
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def _coerce_sources(sources) -> dict:
    if sources is None:
        return {}
    if isinstance(sources, dict):
        return sources
    path = Path(sources)
    if path.is_dir():
        path = path / _SOURCES_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _georef_annotations(annotations) -> list[dict]:
    if annotations is None:
        return []
    if isinstance(annotations, list) and not isinstance(annotations, (str, bytes)):
        found = []
        for item in annotations:
            found.extend(_georef_annotations(item))
        return found
    if isinstance(annotations, dict) and annotations.get("type") in {
        "AnnotationPage",
        "Annotation",
        "Manifest",
        "FeatureCollection",
    }:
        found = []
        _collect_georef(annotations, found)
        return found
    if (
        isinstance(annotations, dict)
        and "body" not in annotations
        and any(isinstance(value, (str, dict, list)) for value in annotations.values())
    ):
        # image id -> annotation
        if annotations and all(isinstance(key, str) for key in annotations):
            bodies = []
            for key, value in annotations.items():
                for annotation in _georef_annotations(value):
                    annotation = dict(annotation)
                    annotation.setdefault("image_id", key)
                    bodies.append(annotation)
            if bodies:
                return bodies
    loaded = _load_annotation_object(annotations)
    found = []
    _collect_georef(loaded, found)
    return found


def _load_annotation_object(annotations):
    if not isinstance(annotations, (str, Path)):
        return annotations
    text = str(annotations)
    path = Path(text)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    from piffle.load_iiif import load_iiif_presentation

    return load_iiif_presentation(text, "infer")


def _collect_georef(obj, found: list[dict]) -> None:
    if isinstance(obj, dict):
        body = obj.get("body")
        motivation = obj.get("motivation")
        if (
            isinstance(body, dict)
            and body.get("features")
            and (
                motivation == "georeferencing"
                or body.get("type") == "FeatureCollection"
            )
        ):
            found.append(
                {
                    "id": obj.get("id"),
                    "target": obj.get("target"),
                    "body": body,
                }
            )
            return
        for value in obj.values():
            if isinstance(value, (dict, list)):
                _collect_georef(value, found)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_georef(item, found)
        return
    motivation = getattr(obj, "motivation", None)
    body = getattr(obj, "body", None)
    if (
        motivation == "georeferencing"
        and isinstance(body, dict)
        and body.get("features")
    ):
        found.append(
            {
                "id": getattr(obj, "id", None),
                "target": getattr(obj, "target", None),
                "body": body,
            }
        )
        return
    for name in ("items", "annotations", "images", "sequences", "canvases"):
        children = getattr(obj, name, None)
        if isinstance(children, list):
            for child in children:
                _collect_georef(child, found)


def _match_annotation(image_id: str, annotations: list[dict], catalog: dict):
    info = catalog.get(image_id) or {}
    needles = {image_id.lower()}
    service = str(info.get("service") or "").rstrip("/").lower()
    if service:
        needles.add(service)
        needles.add(_stem(service).lower())
    for annotation in annotations:
        if annotation.get("image_id") == image_id:
            return annotation
        blob = json.dumps(
            {
                "id": annotation.get("id"),
                "target": annotation.get("target"),
            },
            default=str,
        ).lower()
        if any(needle and needle in blob for needle in needles):
            return annotation
    sheet_ids = list(catalog) or [image_id]
    if len(annotations) == 1 and len(sheet_ids) == 1:
        return annotations[0]
    return None


def _gdal_pixel_to_geo(annotation: dict, source_info: dict | None = None):
    """Pixel coordinates to longitude/latitude with a GDAL GCP transformer.

    Shapely calls the returned function with whole coordinate arrays, so each
    vertex is transformed with ``TransformPoint``. The in-memory dataset and
    the transformer are kept on the function: GDAL's transformer borrows the
    dataset.
    """
    from osgeo import gdal, osr

    body = annotation["body"]
    gcps = []
    max_x = 1
    max_y = 1
    for feature in body.get("features") or []:
        properties = feature.get("properties") or {}
        pixel = properties.get("resourceCoords", properties.get("pixelCoords"))
        coordinates = (feature.get("geometry") or {}).get("coordinates")
        if pixel is None or not coordinates:
            continue
        px, py = float(pixel[0]), float(pixel[1])
        lon, lat = float(coordinates[0]), float(coordinates[1])
        gcps.append(gdal.GCP(lon, lat, 0, px, py))
        max_x = max(max_x, int(px) + 1)
        max_y = max(max_y, int(py) + 1)
    if len(gcps) < 3:
        raise ValueError(
            "An Allmaps annotation needs at least three ground control points"
        )

    width, height = _annotation_size(annotation, source_info)
    width = max(width, max_x)
    height = max(height, max_y)

    dataset = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Byte)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    # EPSG:4326 is latitude, longitude unless this is set. Allmaps GCPs are
    # longitude, latitude.
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dataset.SetGCPs(gcps, srs.ExportToWkt())
    transformer = gdal.Transformer(dataset, None, _gdal_warp_options(body))

    def pixel_to_geo(x, y, z=None):
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        flat_x = x_arr.ravel()
        flat_y = y_arr.ravel()
        out_x = np.empty(flat_x.shape, dtype=float)
        out_y = np.empty(flat_y.shape, dtype=float)
        for index, (px, py) in enumerate(zip(flat_x, flat_y)):
            ok, point = transformer.TransformPoint(False, float(px), float(py))
            if not ok:
                raise RuntimeError(f"GDAL could not transform pixel ({px}, {py})")
            out_x[index] = point[0]
            out_y[index] = point[1]
        out_x = out_x.reshape(x_arr.shape)
        out_y = out_y.reshape(y_arr.shape)
        if z is None:
            return out_x, out_y
        return out_x, out_y, z

    pixel_to_geo.dataset = dataset
    pixel_to_geo.transformer = transformer
    return pixel_to_geo


def _annotation_size(annotation: dict, source_info: dict | None) -> tuple[int, int]:
    target = annotation.get("target")
    source = target.get("source") if isinstance(target, dict) else None
    if isinstance(source, dict) and source.get("width") and source.get("height"):
        return int(source["width"]), int(source["height"])
    if source_info and source_info.get("width") and source_info.get("height"):
        return int(source_info["width"]), int(source_info["height"])
    return 1, 1


def _gdal_warp_options(body: dict) -> list[str]:
    transformation = body.get("transformation") or {}
    kind = (
        str(transformation.get("type") or "polynomial")
        .lower()
        .replace("-", "")
        .replace("_", "")
    )
    options = transformation.get("options") or {}
    order = options.get("order", transformation.get("order"))
    if kind in {"thinplatespline", "tps"}:
        return ["METHOD=GCP_TPS"]
    if kind in {"polynomial2", "poly2"} or order in {2, "2"}:
        return ["METHOD=GCP_POLYNOMIAL", "ORDER=2"]
    if kind in {"polynomial3", "poly3"} or order in {3, "3"}:
        return ["METHOD=GCP_POLYNOMIAL", "ORDER=3"]
    return ["METHOD=GCP_POLYNOMIAL", "ORDER=1"]
