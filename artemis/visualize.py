from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _load_image(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if loaded is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        image = loaded
    else:
        image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def _load_geojson(geojson: dict | str | Path) -> dict:
    if isinstance(geojson, (str, Path)):
        with open(geojson, encoding="utf-8") as handle:
            return json.load(handle)
    return geojson


def _exterior_rings(geometry: dict | None):
    if not geometry:
        return
    kind = geometry.get("type")
    coordinates = geometry.get("coordinates") or []
    if kind == "Polygon" and coordinates:
        yield coordinates[0]
    elif kind == "MultiPolygon":
        for polygon in coordinates:
            if polygon:
                yield polygon[0]


def default_annotator():
    """Label annotator used when ``visualize_predictions`` is called without one.

    Polygon outlines use the same ``color`` palette, so editing this annotator
    changes both the labels and the word polygons.
    """
    import supervision as sv

    return sv.LabelAnnotator(
        color=sv.ColorPalette.DEFAULT,
        text_color=sv.Color.WHITE,
        color_lookup=sv.ColorLookup.CLASS,
        text_padding=4,
        smart_position=True,
    )


def _color_at(color, index):
    by_idx = getattr(color, "by_idx", None)
    if by_idx is not None:
        return by_idx(index)
    return color


def visualize_predictions(
    image: np.ndarray | str | Path,
    geojson: dict | str | Path,
    show_score: bool = True,
    thickness: int = 2,
    annotator=None,
) -> np.ndarray:
    """Draw each word polygon in its own color and return a BGR image.

    ``image`` is a BGR array or a path. ``geojson`` is a FeatureCollection
    (or a path to one) with ``text`` and ``score`` on each feature, as written
    by :func:`artemis.utils.write_pixel_geojson`. With ``show_score``,
    labels look like ``text (0.75)``.

    ``annotator`` is a supervision label annotator, such as
    ``sv.LabelAnnotator``. It is built with :func:`default_annotator` when
    omitted. Each polygon takes the next color from ``annotator.color``.
    """
    import supervision as sv

    if annotator is None:
        annotator = default_annotator()

    scene = _load_image(image)
    document = _load_geojson(geojson)
    palette = annotator.color

    polygons = []
    labels = []
    boxes = []
    for feature in document.get("features") or []:
        properties = feature.get("properties") or {}
        text = "" if properties.get("text") is None else str(properties["text"])
        if show_score and properties.get("score") is not None:
            text = f"{text} ({float(properties['score']):.2f})"
        for ring in _exterior_rings(feature.get("geometry")):
            polygon = np.asarray(ring, dtype=np.float32)
            if len(polygon) < 3:
                continue
            polygons.append(polygon.astype(np.int32))
            labels.append(text)
            boxes.append(
                [
                    float(polygon[:, 0].min()),
                    float(polygon[:, 1].min()),
                    float(polygon[:, 0].max()),
                    float(polygon[:, 1].max()),
                ]
            )

    if not polygons:
        return scene

    for index, polygon in enumerate(polygons):
        scene = sv.draw_polygon(
            scene=scene,
            polygon=polygon,
            color=_color_at(palette, index),
            thickness=thickness,
        )

    detections = sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        class_id=np.arange(len(boxes)),
    )
    return annotator.annotate(scene=scene, detections=detections, labels=labels)
