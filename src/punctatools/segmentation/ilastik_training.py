"""Generate normalized ROI training data for Ilastik pixel classification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tifffile as tiff
from tqdm import tqdm

from punctatools.segmentation.puncta import _normalize_roi_stack, _insert_roi_substack
from punctatools.utils.metadata import build_imagej_metadata


def _generate_training_rois(
    image_stack: np.ndarray,
    image_name: str,
    metadata,
    export_dir: Path,
    norm_method: str = "IQR_scaling",
    signal_ch: int = 1,
    roi_ch: int = -1,
) -> None:
    roi_stack = image_stack[:, roi_ch].copy()
    rois = np.unique(roi_stack)

    normalized_signal = np.zeros_like(roi_stack, dtype=np.uint16)
    roi_export_dir = export_dir / "ROI"
    roi_export_dir.mkdir(parents=True, exist_ok=True)

    for roi_id in rois:
        if roi_id == 0:
            continue

        roi_mask = roi_stack == roi_id
        if not np.any(roi_mask):
            continue

        z_idx, row_idx, col_idx = np.where(roi_mask)
        min_z, max_z = int(z_idx.min()), int(z_idx.max()) + 1
        min_row, max_row = int(row_idx.min()), int(row_idx.max()) + 1
        min_col, max_col = int(col_idx.min()), int(col_idx.max()) + 1

        substack = image_stack[min_z:max_z, :, min_row:max_row, min_col:max_col].copy()

        normalized_substack = _normalize_roi_stack(
            substack,
            target_ch=signal_ch,
            roi_ch=roi_ch,
            roi_label=roi_id,
            method=norm_method,
        )

        roi_mask_sub = np.where(substack[:, roi_ch] == roi_id, 1, 0).astype(np.uint16)

        bbox = (min_z, min_row, min_col, max_z, max_row, max_col)
        normalized_signal = _insert_roi_substack(normalized_signal, normalized_substack, bbox)

        training_stack = np.stack((normalized_substack, roi_mask_sub), axis=1)
        norm_meta = build_imagej_metadata(metadata, training_stack.shape)

        roi_file = roi_export_dir / f"{image_name}_ROI_{roi_id}_{norm_method}.tif"
        tiff.imwrite(
            str(roi_file),
            training_stack.astype(np.uint16),
            imagej=True,
            metadata=norm_meta,
            resolution=(norm_meta["XResolution"], norm_meta["YResolution"]),
        )


def run_ilastik_training(
    input_dir: Path,
    output_dir: Path,
    norm_method: str = "IQR_scaling",
    signal_ch: int = 1,
    roi_ch: int = -1,
) -> None:
    """Generate normalized ROI training TIFFs for all images under *input_dir*."""
    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    tif_paths = sorted(input_dir.rglob("*.tif"))
    if not tif_paths:
        raise FileNotFoundError(f"No TIFF files found under {input_dir}")

    for tif_path in tqdm(tif_paths, desc="Generating Ilastik training ROIs"):
        stack = tiff.imread(str(tif_path))
        metadata = tiff.TiffFile(str(tif_path)).pages[0].tags
        relative = tif_path.relative_to(input_dir)
        out_path = output_dir / relative.parent
        out_path.mkdir(parents=True, exist_ok=True)

        _generate_training_rois(
            image_stack=stack,
            image_name=tif_path.name,
            metadata=metadata,
            export_dir=out_path,
            norm_method=norm_method,
            signal_ch=signal_ch,
            roi_ch=roi_ch,
        )
