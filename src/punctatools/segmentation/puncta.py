from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile as tiff
from cellpose import models
from scipy import ndimage as ndi
from skimage import filters, measure, morphology
from skimage.measure import label, regionprops
from skimage.segmentation import watershed
from tqdm import tqdm

from punctatools.config import CellposePunctaConfig, IlastikPunctaConfig
from punctatools.utils.metadata import build_imagej_metadata


def _normalize_roi_stack(
    multichannel_stack: np.ndarray,
    *,
    target_ch: int,
    roi_ch: int,
    roi_label: int,
    method: str,
) -> np.ndarray:
    signal = multichannel_stack[:, target_ch].astype(np.float32)
    roi_stack = multichannel_stack[:, roi_ch]
    normalized = np.zeros_like(signal, dtype=np.float32)
    mask = roi_stack == roi_label
    roi_values = signal[mask]
    if roi_values.size == 0:
        return normalized.astype(np.uint16)
    if method == "min_max":
        min_val, max_val = float(np.min(roi_values)), float(np.max(roi_values))
        if max_val != min_val:
            normalized[mask] = ((signal[mask] - min_val) / (max_val - min_val)) * 1000 + 500
        else:
            normalized[mask] = 1000
    elif method == "scale_median":
        median = float(np.median(roi_values)) or 1.0
        normalized[mask] = signal[mask] * 1000 / median
    elif method == "IQR_scaling":
        median = float(np.median(roi_values))
        iqr = float(np.percentile(roi_values, 75) - np.percentile(roi_values, 25)) or 1.0
        normalized[mask] = (((signal[mask] - median) / iqr) * 1000) + 1000
    elif method == "zscore":
        mean = float(np.mean(roi_values))
        std = float(np.std(roi_values)) or 1.0
        normalized[mask] = ((signal[mask] - mean) / std) * 1000 + 1000
    else:
        raise ValueError(f"Unsupported normalization method: {method}")
    return np.clip(normalized, 0, 65535).astype(np.uint16)


def _insert_roi_substack(
    destination: np.ndarray,
    substack: np.ndarray,
    bbox: Tuple[int, int, int, int, int, int],
) -> np.ndarray:
    min_z, min_row, min_col, max_z, max_row, max_col = bbox
    dest_copy = destination.copy()
    existing = dest_copy[min_z:max_z, min_row:max_row, min_col:max_col]
    mask = substack != 0
    existing[mask] = substack[mask]
    dest_copy[min_z:max_z, min_row:max_row, min_col:max_col] = existing
    return dest_copy


def _two_channel_watershed(
    stack: np.ndarray,
    *,
    threshold: Optional[float] = None,
    starting_label: int = 1,
) -> Tuple[np.ndarray, int]:
    channel1 = ndi.gaussian_filter(stack[:, 0], sigma=1)
    inverted = channel1.max() - channel1
    channel2 = stack[:, 1]
    if threshold is None:
        threshold = filters.threshold_otsu(channel2)
    binary = channel2 > threshold
    local_max = morphology.local_maxima(channel1)
    markers, _ = ndi.label(local_max)
    labels = watershed(inverted, markers, mask=binary)
    cleaned = np.zeros_like(labels)
    counter = starting_label
    for prop in regionprops(labels):
        if prop.area <= 1:
            continue
        cleaned[labels == prop.label] = counter
        counter += 1
    return cleaned, counter


def _call_ilastik(batch: Sequence["NormROI"], ilastik_path: Path, ilastik_project: Path, output_dir: Path) -> None:
    if not batch:
        return
    file_pattern = os.path.join(output_dir, "{nickname}_pred.tif")
    command = [
        str(ilastik_path),
        "--headless",
        f"--project={ilastik_project}",
        "--export_source='simple segmentation'",
        "--output_format='multipage tiff'",
        f"--output_filename_format='{file_pattern}'",
        "--export_source='Probabilities'",
        "--cutout_subregion '[(None,None,None,0),(None,None,None,1)]'",
    ]
    for item in batch:
        command.append(f"'{item.output_path}'")
    subprocess.run(" ".join(command), shell=True, check=False, text=True,  capture_output=True)


def _add_channel(existing: np.ndarray, new_stack: np.ndarray) -> np.ndarray:
    if new_stack.ndim == 3:
        new_stack = new_stack[:, np.newaxis]
    return np.concatenate([existing, new_stack], axis=1)


class NormROI:
    def __init__(
        self,
        *,
        output_path: Path,
        bbox: Tuple[int, int, int, int, int, int],
        mask_stack: np.ndarray,
        pred_path: Path,
    ) -> None:
        self.output_path = output_path
        self.bbox = bbox
        self.mask_stack = mask_stack
        self.pred_path = pred_path


def run_ilastik_puncta_pipeline(config: IlastikPunctaConfig) -> None:
    tif_paths = sorted(config.input_dir.expanduser().resolve().rglob("*.tif"))
    input_root: Path = Path(config.input_dir).expanduser().resolve()
    output_root: Path = Path(config.output_dir).expanduser().resolve()
    for tif_path in tqdm(tif_paths, desc="Ilastik puncta segmentation"):
        stack = tiff.imread(str(tif_path))
        metadata = tiff.TiffFile(str(tif_path)).pages[0].tags
        roi_stack = stack[:, config.roi_ch]
        rois = np.unique(roi_stack)
        normalized_signal = np.zeros_like(roi_stack, dtype=np.uint16)
        roi_export_dir = (config.output_dir / f"{tif_path.name}_ROI").resolve()
        roi_export_dir.mkdir(parents=True, exist_ok=True)
        prepared: List[NormROI] = []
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
            substack = stack[min_z:max_z, :, min_row:max_row, min_col:max_col].copy()
            normalized_substack = _normalize_roi_stack(
                substack,
                target_ch=config.signal_ch,
                roi_ch=config.roi_ch,
                roi_label=roi_id,
                method=config.norm_method,
            )
            normalized_signal = _insert_roi_substack(
                normalized_signal, normalized_substack, (min_z, min_row, min_col, max_z, max_row, max_col)
            )
            roi_mask_sub = (substack[:, config.roi_ch] == roi_id).astype(np.uint16)
            training_stack = np.stack((normalized_substack, roi_mask_sub), axis=1)
            normalized_meta = build_imagej_metadata(metadata, training_stack.shape)
            roi_file = roi_export_dir / f"{tif_path.stem}_roi_{roi_id}_{config.norm_method}.tif"
            tiff.imwrite(
                str(roi_file),
                training_stack.astype(np.uint16),
                imagej=True,
                metadata=normalized_meta,
                resolution=(normalized_meta["XResolution"], normalized_meta["YResolution"]),
            )
            if (
                training_stack.ndim == 4
                and training_stack.shape[0] > 1
                and training_stack.shape[2] > 31
                and training_stack.shape[3] > 31
            ):
                pred_file = roi_export_dir / f"{tif_path.stem}_roi_{roi_id}_{config.norm_method}_pred.tiff"
                prepared.append(NormROI(output_path=roi_file, bbox=(min_z, min_row, min_col, max_z, max_row, max_col), mask_stack=roi_mask_sub, pred_path=pred_file))
        _call_ilastik(prepared, config.ilastik_path, config.ilastik_model, roi_export_dir)
        ilastik_channel = np.zeros_like(roi_stack, dtype=np.uint16)
        puncta_channel = np.zeros_like(roi_stack, dtype=np.uint16)
        next_label = 1
        for item in prepared:
            pred_stack = tiff.imread(str(item.pred_path))
            pred_stack = np.where(item.mask_stack, pred_stack, 0)
            norm_stack = tiff.imread(str(item.output_path))[:, 0]
            combined = np.stack((norm_stack, pred_stack), axis=1)
            ilastik_channel = _insert_roi_substack(ilastik_channel, pred_stack, item.bbox)
            segmented, next_label = _two_channel_watershed(combined, threshold=50, starting_label=next_label)
            puncta_channel = _insert_roi_substack(puncta_channel, segmented, item.bbox)
        if roi_export_dir.exists():
            shutil.rmtree(roi_export_dir)
        fullstack = stack.copy()
        fullstack = _add_channel(fullstack, normalized_signal)
        if config.show_score:
            fullstack = _add_channel(fullstack, ilastik_channel)
        fullstack = _add_channel(fullstack, puncta_channel)
        updated_meta = build_imagej_metadata(metadata, fullstack.shape)
        relative = tif_path.relative_to(input_root)
        output_dir = (output_root / relative).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / tif_path.name
        tiff.imwrite(
            str(output_file),
            fullstack.astype(np.uint16),
            imagej=True,
            metadata=updated_meta,
            resolution=(updated_meta["XResolution"], updated_meta["YResolution"]),
        )


def _should_process_roi(mask: np.ndarray, target: np.ndarray, threshold: float) -> bool:
    area = np.sum(mask)
    if area == 0:
        return False
    covered = np.sum(target[mask > 0] > 0)
    return covered >= threshold * area


def _segment_slice_with_cellpose(
    model: models.Cellpose,
    roi_slice: np.ndarray,
    target_slice: np.ndarray,
    *,
    roi_value: int,
    percentile: int,
    blur_ksize: Tuple[int, int],
    blur_sigma: float,
    diameter: Optional[int],
    flow_threshold: float,
    cellprob_threshold: float,
) -> np.ndarray:
    label_mask = roi_slice == roi_value
    props = regionprops(label_mask.astype(int))
    if not props:
        return np.zeros_like(target_slice, dtype=np.uint16)
    bbox = props[0].bbox
    masked = np.where(label_mask, target_slice, 0)
    values = masked[masked > 0]
    if values.size == 0:
        return np.zeros_like(target_slice, dtype=np.uint16)
    threshold = np.percentile(values, percentile)
    masked[masked < threshold] = 0
    blurred = cv2.GaussianBlur(masked, blur_ksize, blur_sigma)
    min_row, min_col, max_row, max_col = bbox
    zoomed = blurred[min_row:max_row, min_col:max_col]
    masks, *_ = model.eval(
        zoomed,
        diameter=diameter,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        channels=[0, 0],
    )
    result = np.zeros_like(target_slice, dtype=np.uint16)
    unique_masks = np.unique(masks)
    label_counter = 2
    for mask_value in unique_masks:
        if mask_value == 0:
            continue
        mask = masks == mask_value
        labeled, num_features = ndi.label(mask)
        for idx in range(1, num_features + 1):
            masks[labeled == idx] = label_counter
            label_counter += 1
    region = result[min_row:max_row, min_col:max_col]
    region[masks > 0] = masks[masks > 0]
    result[min_row:max_row, min_col:max_col] = region
    return result


def _list_roi_slices(stack: np.ndarray) -> dict:
    roi_ranges = {}
    for z in range(stack.shape[0]):
        labels = np.unique(stack[z])
        labels = labels[labels != 0]
        for roi in labels:
            roi_ranges.setdefault(roi, [z, z])
            roi_ranges[roi][1] = z
    return {roi: tuple(bounds) for roi, bounds in roi_ranges.items()}


def _correct_puncta_labels(puncta: np.ndarray, cells: np.ndarray, roi_ch: int, overlap_threshold: float) -> np.ndarray:
    corrected = puncta.copy()
    cells = cells[:, roi_ch]
    roi_ranges = _list_roi_slices(cells)
    max_label_value = len(np.unique(puncta))
    for roi, (start, end) in tqdm(roi_ranges.items(), desc="Correcting puncta labels"):
        for z in range(start, end):
            slice_a = corrected[z]
            slice_b = corrected[z + 1]
            roi_mask_a = cells[z] == roi
            roi_mask_b = cells[z + 1] == roi
            puncta_a = np.where(roi_mask_a, slice_a, 0)
            puncta_b = np.where(roi_mask_b, slice_b, 0)
            labels_a = np.unique(puncta_a[puncta_a != 0])
            if labels_a.size == 0:
                continue
            labels_b = np.unique(puncta_b[puncta_b != 0])
            new_label = 10_000
            for label_value in labels_b:
                puncta_b[puncta_b == label_value] = new_label
                new_label += 1
            labels_b = np.unique(puncta_b[puncta_b != 0])
            for label_value in labels_a:
                mask_a = puncta_a == label_value
                best_match = None
                best_overlap = 0.0
                for candidate in labels_b:
                    mask_b = puncta_b == candidate
                    overlap = np.sum(mask_a & mask_b) / np.sum(mask_a)
                    if overlap > best_overlap and overlap > overlap_threshold:
                        best_overlap = overlap
                        best_match = candidate
                if best_match is not None:
                    puncta_b[puncta_b == best_match] = label_value
            labels_b = np.unique(puncta_b[puncta_b != 0])
            for candidate in labels_b:
                if candidate not in labels_a and candidate != 0:
                    max_label_value += 1
                    puncta_b[puncta_b == candidate] = max_label_value
            corrected[z + 1][roi_mask_b] = puncta_b[roi_mask_b]
    return corrected


def run_cellpose_puncta_pipeline(config: CellposePunctaConfig) -> None:
    # Normalize input root once and reuse it everywhere
    model = models.Cellpose(model_type=config.cellpose_model, gpu=config.use_gpu)
    input_root: Path = Path(config.input_folder).expanduser().resolve()
    output_root: Path = Path(config.output_folder).expanduser().resolve()
    tif_paths = sorted(input_root.rglob("*.tif"))
    for tif_path in tqdm(tif_paths, desc="Cellpose puncta segmentation"):
        stack = tiff.imread(str(tif_path))
        metadata = tiff.TiffFile(str(tif_path)).pages[0].tags
        roi_channel = stack[:, config.roi_ch]
        target_channel = stack[:, config.trgt_ch].copy()
        percentile_value = np.percentile(target_channel, 75)
        target_channel = np.where(target_channel >= percentile_value, target_channel, 0)
        puncta_stack = np.zeros_like(target_channel, dtype=np.uint16)
        for z in range(roi_channel.shape[0]):
            unique_labels = np.unique(roi_channel[z])
            for label_value in unique_labels:
                if label_value == 0:
                    continue
                roi_mask = roi_channel[z] == label_value
                if not _should_process_roi(roi_mask, target_channel[z], config.coverage_threshold):
                    continue
                segmented = _segment_slice_with_cellpose(
                    model,
                    roi_channel[z],
                    target_channel[z],
                    roi_value=label_value,
                    percentile=config.percentile,
                    blur_ksize=config.blur_ksize,
                    blur_sigma=config.blur_sigma,
                    diameter=config.diameter,
                    flow_threshold=config.flow_threshold,
                    cellprob_threshold=config.cellprob_threshold,
                )
                puncta_stack[z] = np.where(segmented > 0, segmented, puncta_stack[z])
        corrected = _correct_puncta_labels(puncta_stack, stack, roi_ch=config.roi_ch, overlap_threshold=config.overlap_threshold)
        fullstack = np.concatenate([stack, corrected[:, np.newaxis, ...]], axis=1)
        updated_meta = build_imagej_metadata(metadata, fullstack.shape)
        relative = tif_path.relative_to(input_root)
        output_path = (output_root/ relative).with_suffix(".tif")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tiff.imwrite(
            str(output_path),
            fullstack.astype(np.uint16),
            imagej=True,
            metadata=updated_meta,
            resolution=(updated_meta["XResolution"], updated_meta["YResolution"]),
        )


def run_puncta_segmentation(config: dict) -> None:
    method = (config.get("segmentation_method") or "cellpose").lower()
    if method == "cellpose":
        cfg = CellposePunctaConfig.from_mapping(config)
        run_cellpose_puncta_pipeline(cfg)
    elif method == "ilastik":
        cfg = IlastikPunctaConfig.from_mapping(config)
        run_ilastik_puncta_pipeline(cfg)
    else:
        raise ValueError(f"Unsupported puncta segmentation method: {method}")
