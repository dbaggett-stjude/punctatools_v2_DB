from __future__ import annotations

import numpy as np
import tifffile as tiff
from cellpose import models
from skimage import exposure
from tqdm import tqdm
from pathlib import Path

from punctatools.config import ROISegmentationConfig
from punctatools.utils.metadata import build_imagej_metadata


def _normalize_channel(channel: np.ndarray) -> np.ndarray:
    return exposure.rescale_intensity(channel, out_range=(0, 65535)).astype(np.uint16)


def _normalize_stack(stack: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(stack, dtype=np.uint16)
    for z in range(stack.shape[0]):
        for c in range(stack.shape[1]):
            normalized[z, c] = _normalize_channel(stack[z, c])
    return normalized


def _segment_stack(
    stack: np.ndarray,
    *,
    model: models.Cellpose,
    diameter: Optional[int],
    channels: Sequence[int],
    flow_threshold: float,
    cellprob_threshold: float,
    channel_axis: int,
    z_axis: int
) -> np.ndarray:
    normalized = _normalize_stack(stack)
    masks = model.eval(
        normalized,
        diameter=diameter,
        channels=channels,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        channel_axis = channel_axis,
        z_axis = z_axis
    )[0]
    return masks.astype(np.uint16)


def _stitch_labels(stack: np.ndarray, overlap_threshold: float) -> np.ndarray:
    stitched = stack.copy()
    max_label_value = 0
    for z in range(stack.shape[0] - 1):
        slice_a = stitched[z]
        slice_b = stitched[z + 1]
        labels_a = np.unique(slice_a[slice_a != 0])
        labels_b = np.unique(slice_b[slice_b != 0])
        label_offset = 10_000
        for label in labels_b:
            slice_b[slice_b == label] = label_offset
            label_offset += 1
        labels_b = np.unique(slice_b[slice_b != 0])
        for label in labels_a:
            mask_a = slice_a == label
            best_match = None
            best_overlap = 0.0
            for candidate in labels_b:
                mask_b = slice_b == candidate
                overlap = np.sum(mask_a & mask_b) / np.sum(mask_a)
                if overlap > best_overlap and overlap > overlap_threshold:
                    best_overlap = overlap
                    best_match = candidate
            if best_match is not None:
                slice_b[slice_b == best_match] = label
        labels_b = np.unique(slice_b[slice_b != 0])
        max_label_value = max(max_label_value, labels_a.max(initial=0))
        for new_label in labels_b:
            if new_label not in labels_a and new_label != 0:
                max_label_value += 1
                slice_b[slice_b == new_label] = max_label_value
        stitched[z + 1] = slice_b
    return stitched


def _combine_original_and_masks(stack: np.ndarray, masks: np.ndarray) -> np.ndarray:
    if stack.ndim == 3:
        stack = stack[:, np.newaxis, :, :]
    if masks.ndim == 3:
        masks = masks[:, np.newaxis, :, :]
    return np.concatenate([stack, masks], axis=1)


def run_roi_segmentation(config: ROISegmentationConfig) -> None:
    model = models.Cellpose(model_type=config.cellpose_model, gpu=config.use_gpu)

    # Normalize input root once and reuse it everywhere
    input_root: Path = Path(config.input_folder).expanduser().resolve()
    input_paths = sorted(input_root.rglob("*.tif"))

    if not input_paths:
        raise FileNotFoundError(f"No TIFF files found under {input_root}")
    for tif_path in tqdm(input_paths, desc="ROI segmentation"):
        ##Pulling the shape and axis ordering from the tifffile metadata
        with tiff.TiffFile(tif_path) as tif:
            series = tif.series[0]
        #    print("shape:", series.shape)
        #    print("axes :", series.axes)
            stack_channel_axis = series.axes.index("C")
            stack_z_axis = series.axes.index("Z")
        stack = tiff.imread(str(tif_path))

        metadata = tiff.TiffFile(str(tif_path)).pages[0].tags
        masks = _segment_stack(
            stack,
            model=model,
            diameter=config.diameter,
            channels=config.channels,
            flow_threshold=config.flow_threshold,
            cellprob_threshold=config.cellprob_threshold,
            channel_axis = stack_channel_axis,
            z_axis = stack_z_axis
        )
        stitched = _stitch_labels(masks, overlap_threshold=config.overlap_threshold)
        combined = _combine_original_and_masks(stack, stitched)
        relative = tif_path.relative_to(input_root)
        output_path = (config.output_folder / relative).with_suffix(".tif")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        updated_meta = build_imagej_metadata(metadata, combined.shape)
        tiff.imwrite(
            str(output_path),
            combined.astype(np.uint16),
            imagej=True,
            metadata=updated_meta,
            resolution=(updated_meta["XResolution"], updated_meta["YResolution"]),
        )
