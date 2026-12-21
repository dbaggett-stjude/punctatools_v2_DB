import numpy as np
import tifffile as tiff
from typing import Dict, Tuple
import os
import sys
import re
import json


# -----------------------------
# METADATA HANDLING (FIXED)
# -----------------------------
def update_metadata(input_metadata, image_stack_shape):
    """
    Update the metadata of the output image stack using the new shape of the image stack and metadata of input image.
    """
    spacing = re.search(r'spacing=([\d.]+)', input_metadata['ImageDescription'].value).group(1)
    unit = re.search(r'unit=(\w+)', input_metadata['ImageDescription'].value)
    unit = unit.group(1) if unit else 'pixel'
    yunit = re.search(r'yunit=(\w+)', input_metadata['ImageDescription'].value)
    yunit = yunit.group(1) if yunit else unit
    zunit = re.search(r'zunit=(\w+)', input_metadata['ImageDescription'].value)
    zunit = zunit.group(1) if zunit else unit

    x_res_num, x_res_den = input_metadata['XResolution'].value
    y_res_num, y_res_den = input_metadata['YResolution'].value

    image_description = (
        f"ImageJ=1.11a\n"
        f"images={image_stack_shape[0] * image_stack_shape[1]}\n"
        f"channels={image_stack_shape[1]}\n"
        f"slices={image_stack_shape[0]}\n"
        f"hyperstack=True\n"
        f"mode=composite\n"
        f"finterval=0.0\n"
        f"spacing={spacing}\n"
        f"unit={unit}\n"
        f"yunit={yunit}\n"
        f"zunit={zunit}\n"
        f"tunit=sec"
    )
    new_metadata = input_metadata
    new_metadata['ImageDescription'].value = image_description
    new_metadata['XResolution'].value = (x_res_num, x_res_den)
    new_metadata['YResolution'].value = (y_res_num, y_res_den)
    new_metadata_dict = {tag.name: tag.value for tag in new_metadata.values()}

    ##print('input metadata:')
    ##print(input_metadata)
    ##print('new_metadata:')
    ##print(new_metadata)
    return new_metadata_dict


# -----------------------------
# FILE MATCHING (BATCH)
# -----------------------------
def get_all_matching_files(dir_a, dir_b, extension=".tif"):
    files = []

    for root, _, filenames in os.walk(dir_a):
        for f in filenames:
            if not f.endswith(extension):
                continue

            rel_path = os.path.relpath(os.path.join(root, f), dir_a)
            counterpart = os.path.join(dir_b, rel_path)

            if os.path.exists(counterpart):
                files.append(rel_path)

    return files


# -----------------------------
# OVERLAP MATRIX
# -----------------------------

def compute_overlap_matrix(large_roi, small_roi):
    flat_large = large_roi.ravel().astype(np.int64)
    flat_small = small_roi.ravel().astype(np.int64)

    max_large = int(flat_large.max()) + 1
    max_small = int(flat_small.max()) + 1

    # Create combined indices
    combined = flat_large * max_small + flat_small

    # Safe minlength
    minlength = max_large * max_small

    counts = np.bincount(combined, minlength=minlength)

    print("Expected size:", max_large * max_small)
    print("Actual size:", counts.size)

    if max_large * max_small > 1e8:
        raise ValueError("Overlap matrix too large — check ROI labeling.")

    overlap_matrix = counts.reshape((max_large, max_small))

    return overlap_matrix



# -----------------------------
# MATCHING
# -----------------------------
def match_rois(large_roi, small_roi, overlap_threshold=0.2):
    overlap_matrix = compute_overlap_matrix(large_roi, small_roi)

    flat_small = small_roi.ravel()
    small_sizes = np.bincount(flat_small)

    best_large = np.argmax(overlap_matrix, axis=0)
    overlap_sizes = np.max(overlap_matrix, axis=0)

    overlap_fraction = overlap_sizes / (small_sizes + 1e-8)

    candidate_pairs = []

    for s_label in range(1, overlap_matrix.shape[1]):
        if overlap_fraction[s_label] >= overlap_threshold:
            l_label = best_large[s_label]
            if l_label != 0:
                score = overlap_matrix[l_label, s_label]
                candidate_pairs.append((score, l_label, s_label))

    # 1-to-1 enforcement
    candidate_pairs.sort(reverse=True)

    used_large = set()
    final_map = {}

    for score, l_label, s_label in candidate_pairs:
        if l_label not in used_large:
            final_map[s_label] = l_label
            used_large.add(l_label)

    return final_map


# -----------------------------
# MERGE (WHOLE CELL)
# -----------------------------
def merge_rois(large_roi, small_roi, label_map):
    output = large_roi.copy()
    current_max = output.max()

    matched_small = set(label_map.keys())

    for s_label, l_label in label_map.items():
        output[small_roi == s_label] = l_label

    all_small = set(np.unique(small_roi))
    all_small.discard(0)

    unmatched_small = all_small - matched_small

    for s_label in unmatched_small:
        current_max += 1
        output[small_roi == s_label] = current_max

    return output


# -----------------------------
# INNER / OUTER
# -----------------------------
def split_inner_outer(large_roi, small_roi, label_map):
    inner = np.zeros_like(large_roi, dtype=np.int32)
    outer = np.zeros_like(large_roi, dtype=np.int32)

    # ✅ FULL SMALL ROI as inner
    for s_label, l_label in label_map.items():
        inner[small_roi == s_label] = l_label

    outer_mask = (large_roi > 0) & (inner == 0)
    outer[outer_mask] = large_roi[outer_mask]

    return inner, outer


def process_pair(large_path, small_path, rel_path, out_dirs, roi_channel):

    large_img = tiff.imread(large_path)
    small_img = tiff.imread(small_path)

    large_roi = large_img[:,roi_channel,:,:]
    small_roi = small_img[:,roi_channel,:,:]

    # --- Metadata ---
    with tiff.TiffFile(large_path) as tif:
        metadata = tiff.TiffFile(str(large_path)).pages[0].tags

    # --- Matching + merging ---
    label_map = match_rois(large_roi, small_roi)

    whole_cell_roi = merge_rois(large_roi, small_roi, label_map)
    inner_roi, outer_roi = split_inner_outer(large_roi, small_roi, label_map)

    #make duplicates of the whole stack of the outer_roi_file
    whole_stack = large_img.copy()
    inner_stack = large_img.copy()
    outer_stack = large_img.copy()

    #overwrite the roi channel with the updated masks
    whole_stack[:,roi_channel,:,:] = whole_cell_roi
    inner_stack[:,roi_channel,:,:] = inner_roi
    outer_stack[:,roi_channel,:,:] = outer_roi

    #update the metadata for each stack
    whole_metadata = update_metadata(metadata,whole_stack.shape)
    inner_metadata = update_metadata(metadata,inner_stack.shape)
    outer_metadata = update_metadata(metadata,outer_stack.shape)

    # --- Build output paths (preserve structure) ---
    base_name = os.path.splitext(rel_path)[0]

    whole_path = os.path.join(out_dirs["whole"], base_name + ".tif")
    inner_path = os.path.join(out_dirs["inner"], base_name + ".tif")
    outer_path = os.path.join(out_dirs["outer"], base_name + ".tif")

    # Ensure directories exist
    os.makedirs(os.path.dirname(whole_path), exist_ok=True)
    os.makedirs(os.path.dirname(inner_path), exist_ok=True)
    os.makedirs(os.path.dirname(outer_path), exist_ok=True)

    # --- Save ---
    tiff.imwrite(whole_path,
                whole_stack.astype(np.uint16),
                imagej=True,
                metadata = whole_metadata,
                resolution = (whole_metadata['XResolution'],whole_metadata['YResolution']))
    tiff.imwrite(inner_path,
                inner_stack.astype(np.uint16),
                imagej=True,
                metadata = inner_metadata,
                resolution = (inner_metadata['XResolution'],inner_metadata['YResolution']))
    tiff.imwrite(outer_path,
                outer_stack.astype(np.uint16),
                imagej=True,
                metadata = outer_metadata,
                resolution = (outer_metadata['XResolution'],outer_metadata['YResolution']))
    print(f"Processed: {rel_path}")



def process_directories(
    large_dir,
    small_dir,
    output_dir,
    roi_channel=2,
    extension = 'tif'
):
    matches = get_all_matching_files(large_dir, small_dir,extension)

    print(f"Found {len(matches)} matching files\n")

    # --- Define output root folders ---
    out_dirs = {
        "whole": os.path.join(output_dir, "whole_cell"),
        "inner": os.path.join(output_dir, "inner"),
        "outer": os.path.join(output_dir, "outer")
    }

    # Create top-level dirs
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    # --- Process all files ---
    for rel_path in matches:
        large_path = os.path.join(large_dir, rel_path)
        small_path = os.path.join(small_dir, rel_path)

        process_pair(
            large_path,
            small_path,
            rel_path,
            out_dirs,
            roi_channel
        )

def main(config_path: str) -> None:


    ###Json file should include full-cell ROI, nuclei-only ROI, and ROI ch designation
    with open(config_path) as config_file:
        config = json.load(config_file)
    print("Loaded configuration:")
    for key in config: 
        print(f"key:{key}  , value: {config[key]}")
    required_keys = ['large_dir','small_dir','output_dir',"roi_channel"]
    
    missing = [k for k in required_keys if k not in config]

    if missing:
        raise ValueError(f"Missing required config keys: {missing}")
    
    config.setdefault("roi_channel", 2)
    config.setdefault("extension",'.tif')
    
    process_directories(config["large_dir"], config["small_dir"],config["output_dir"],config["roi_channel"],config["extension"])
        



# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python split_cyto_nucleus_ROI.py <params.json>")
        sys.exit(1)
    main(sys.argv[1])