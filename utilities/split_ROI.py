# -*- coding: utf-8 -*-
"""
Created on Fri May 30 13:35:45 2025
Updated on Thu Dec 3 2026

@author: dbaggett
"""
##libraries for general file manipulation
import json
import sys
import os
from tqdm import tqdm
##libraries for manipulating images
import tifffile as tiff
import numpy as np
from scipy import stats


##Goal is to create a script that goes down two directories, identifying two different ROI segmentations of the same Cell
##First, gather lists of ROI, including subdir
##make sure they match
##Identify the ROI channel and compare
##make two new files:
    ##copy over the non-ROI channels
    ##make one with a copy of just the 
    
def get_all_matching_files(Dir_A, Dir_B, extension):
    relative_files_A = set()
    for root, _, files in os.walk(Dir_A):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, Dir_A)
            if rel_path.endswith(extension):
                relative_files_A.add(rel_path)
            
    relative_files_B = set()
    for root, _, files in os.walk(Dir_B):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, Dir_B)
            if rel_path.endswith(extension):
                relative_files_B.add(rel_path)
    common_files = relative_files_A & relative_files_B
    return(common_files)


    
    
    ##Match the ROI files by the last subdirectory, and the filename
    

def main(config_path: str) -> None:
    ##Expected json Arguments:
    ##{
    ##"ROI_file_extension" : '.tif',
    ##"big_ROI_dir" : PATH,
    ##"small_ROI_dir" : PATH,
    ##"outer_ROI_dir_out" : PATH,
    ##"inner_ROI_dir_out" : PATH,
    ##"ROI_ch" : int
    ##}
    ###Json file should include full-cell ROI, nuclei-only ROI, and ROI ch designation
    with open(config_path) as config_file:
        config = json.load(config_file)
    print("Loaded configuration:")
    for key in config:
        print(f"key:{key}  , value: {config[key]}")
    ##prepare the output_ROI_directories:
    os.makedirs(config['outer_ROI_dir_out'], exist_ok=True)
    os.makedirs(config['inner_ROI_dir_out'], exist_ok=True)
    ##identify the common ROI files in big_dir and small_dir
    file_set = get_all_matching_files(
        config['big_ROI_dir'],
        config['small_ROI_dir'],
        config['ROI_file_extension'],
    )
    for file in tqdm(file_set, desc="Images being processed"):
        big_ROI_file = os.path.join(config['big_ROI_dir'], file)
        small_ROI_file = os.path.join(config['small_ROI_dir'], file)
        outer_write_file = os.path.join(config['outer_ROI_dir_out'], file)
        inner_write_file = os.path.join(config['inner_ROI_dir_out'], file)
        if os.path.exists(outer_write_file) and os.path.exists(inner_write_file):
            print(f"the output {outer_write_file} already exists.")
            continue

        with tiff.TiffFile(str(big_ROI_file)) as big_tif:
            big_bioimage = big_tif.asarray()
            imagej_metadata = big_tif.imagej_metadata or {}
            source_tags = big_tif.pages[0].tags
            x_resolution = source_tags['XResolution'].value
            y_resolution = source_tags['YResolution'].value
            source_metadata_tags = {
                tag.name: tag.value for tag in source_tags.values()
            }
            preserved_tags = {
                output_name: source_metadata_tags[tag_name]
                for tag_name, output_name in (
                    ('ResolutionUnit', 'resolutionunit'),
                    ('Software', 'software'),
                    ('DateTime', 'datetime'),
                )
                if tag_name in source_metadata_tags
            }
        small_bioimage = tiff.imread(str(small_ROI_file))

        print(big_bioimage.shape)
        big_ROI = big_bioimage[:, config['ROI_ch'], :, :]
        small_ROI = small_bioimage[:, config['ROI_ch'], :, :]
        if big_ROI.shape != small_ROI.shape:
            raise ValueError(
                f"ROI dimensions do not match for {file}: "
                f"{big_ROI.shape} != {small_ROI.shape}"
            )
        labels = np.unique(small_ROI)
        max_label = labels.max() if labels.size else 0

        # Map each small ROI label to the most common overlapping big ROI label.
        mapping = np.zeros(max_label + 1, dtype=big_ROI.dtype)
        for lab in labels:
            if lab == 0:
                mapping[lab] = 0
            else:
                vals = big_ROI[small_ROI == lab]
                m = stats.mode(vals, keepdims=False)
                mode_val = m.mode if hasattr(m, "mode") else m[0]
                mapping[lab] = np.asarray(mode_val).item()

        # Outer difference: remove small_ROI pixels from big_ROI.
        outer_ROI = np.where(small_ROI != 0, 0, big_ROI)
        # Inner difference: retain small labels using their corresponding big labels.
        inner_ROI = np.where(small_ROI != 0, mapping[small_ROI], 0)

        # Keep every channel except the selected ROI channel unchanged.
        outer_ROI_stack = big_bioimage.copy()
        outer_ROI_stack[:, config['ROI_ch'], :, :] = outer_ROI
        inner_ROI_stack = big_bioimage.copy()
        inner_ROI_stack[:, config['ROI_ch'], :, :] = inner_ROI

        os.makedirs(os.path.dirname(outer_write_file), exist_ok=True)
        os.makedirs(os.path.dirname(inner_write_file), exist_ok=True)
        write_options = {
            'imagej': True,
            'metadata': imagej_metadata,
            'resolution': (x_resolution, y_resolution),
        }
        write_options.update(preserved_tags)
        tiff.imwrite(str(outer_write_file), outer_ROI_stack, **write_options)
        tiff.imwrite(str(inner_write_file), inner_ROI_stack, **write_options)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python split_cyto_nucleus_ROI.py <params.json>")
        sys.exit(1)
    main(sys.argv[1])
    