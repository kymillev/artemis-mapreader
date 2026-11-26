"""
MapReader runner that uses the torch text spotter.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pandas as pd
import torch
from mapreader import load_patches

from maptext_torch.architecture import SCORE_THRESHOLD, VOC_SIZE
from artemis.utils import predictions_to_dataframe
from maptext_torch.labels import character_table, ctc_decode
from maptext_torch.predictor import MapTextPredictor

try:
    from mapreader.spot_text.runner_base import DetRecRunner
except ImportError as exc:
    raise ImportError(
        "MapTextTorchRunner needs MapReader. "
        "The spotter itself is maptext_torch.predictor.MapTextPredictor."
    ) from exc


class MapTextTorchRunner(DetRecRunner):
    """Spot text on MapReader patches. Pass a ``.pth`` file; there is no config file."""

    def __init__(
        self,
        patch_df: pd.DataFrame | str | Path,
        parent_df: pd.DataFrame | str | Path | None = None,
        weights_file: str | Path = "weights/rumsey-finetune.pth",
        device: str = "default",
        delimiter: str = ",",
        score_threshold: float = SCORE_THRESHOLD,
    ) -> None:
        self._load_df(patch_df, parent_df, delimiter)
        self.patch_predictions = {}
        self.parent_predictions = {}
        self.geo_predictions = {}
        self.search_results = {}

        self.voc_size = VOC_SIZE
        self.CTLABELS = character_table(self.voc_size)
        self.predictor = MapTextPredictor(
            weights_file,
            device=device,
            score_threshold=score_threshold,
        )

    def _ctc_decode_recognition(self, rec):
        return ctc_decode(rec, self.CTLABELS, self.voc_size)


def run_text_recognition(
    patch_dir: str | Path,
    sheet_dir: str | Path,
    data_dir: str | Path,
    prefix: str,
    weights_path: str | Path,
    patch_ext: str = "jpg",
    sheet_ext: str = "jpg",
    deduplicate: bool = True,
    min_ioa: float = 0.5,
    skip_if_exists: bool = True,
    add_geo_info: bool = False,
    device: str = "default",
) -> dict:
    """Spot text with :class:`MapTextTorchRunner` and write the same CSVs MapReader does.

    An existing sheet CSV is reloaded when ``skip_if_exists`` is set.
    ``sheet_dir`` may be empty: the parent id is read from each patch name,
    which is how IIIF region patches are stitched.
    """
    data_dir = Path(data_dir)
    patch_preds_path = data_dir / f"{prefix}_patch_preds.csv"
    sheet_preds_path = data_dir / f"{prefix}_sheet_preds.csv"

    if skip_if_exists and sheet_preds_path.exists():
        print(f"Loading existing predictions from {sheet_preds_path}")
        return {
            "predictions": pd.read_csv(sheet_preds_path),
            "patch_preds_path": patch_preds_path,
            "sheet_preds_path": sheet_preds_path,
        }

    print(f"Loading patches in {patch_dir}")
    # Patch filenames already carry the parent id and pixel bounds. An empty
    # sheet folder (IIIF regions, with no downloaded parent image) must not
    # be passed through: load_patches raises when a parent directory is empty.
    sheet_path = Path(sheet_dir)
    parent_paths: str | Path | bool = sheet_dir
    if not sheet_path.is_dir() or not any(sheet_path.glob(f"*.{sheet_ext}")):
        parent_paths = False
    images = load_patches(
        patch_paths=str(patch_dir),
        patch_file_ext=patch_ext,
        parent_paths=parent_paths,
        parent_file_ext=sheet_ext,
        add_geo_info=add_geo_info,
    )
    print(images)
    parent_df, patch_df = images.convert_images()

    print(f"Weights: {weights_path}")
    runner = MapTextTorchRunner(
        patch_df,
        parent_df,
        weights_file=weights_path,
        device=device,
    )
    with torch.inference_mode():
        patch_preds = runner.run_all()

    df_patches = predictions_to_dataframe(patch_preds)
    df_patches.to_csv(patch_preds_path, index=False)
    print(f"Patch predictions {df_patches.shape} -> {patch_preds_path}")

    print("Merging patch predictions onto sheets")
    parent_preds = runner.convert_to_parent_pixel_bounds(
        return_dataframe=False,
        deduplicate=deduplicate,
        min_ioa=min_ioa,
    )
    df_sheets = predictions_to_dataframe(parent_preds)
    df_sheets.to_csv(sheet_preds_path, index=False)
    print(f"Sheet predictions {df_sheets.shape} -> {sheet_preds_path}")

    return {
        "predictions": df_sheets,
        "patch_preds_path": patch_preds_path,
        "sheet_preds_path": sheet_preds_path,
        "runner": runner,
    }
