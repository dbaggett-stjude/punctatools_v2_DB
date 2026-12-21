# -*- coding: utf-8 -*-
"""
@author: dbaggett-stjude
"""
##libraries for general file manipulation
import json
import sys
import os
from tqdm import tqdm
import re
import pandas as pd
##libraries specific for opening bioformatted image data
import javabridge
import bioformats
from bioformats import logback
from bioformats.omexml import OMEXML
##libraries for manipulating images
import tifffile as tiff
import numpy as np
from skimage.morphology import binary_erosion, ball, disk
from skimage.measure import regionprops
from scipy.spatial import KDTree


##Goal is to create a script opens a diff file, identifies the ROI channel, then creates a matrix (as a dataframe) that details distances of ROI from each other 
##First, open the tiff and get spacing metadata
##Identify the ROI channel and extract
##Build an algorithm to ID each ROI, then extract only the border pixels and build a kd-tree for them
##Use the kd-trees to efficiently search the distances between ROI and make a matrix
    
def load_bioimage(image_path):
    #read metadata
    ome_xml = bioformats.get_omexml_metadata(image_path)
    meta = OMEXML(ome_xml)
    size_z = meta.image().Pixels.SizeZ
    size_c = meta.image().Pixels.SizeC
    size_t = meta.image().Pixels.SizeT
    pixel_type = meta.image().Pixels.PixelType
    print(f"Z-stack size: {size_z}, Channels: {size_c}, Timepoints: {size_t}, Type: {pixel_type}")
    # Initialize reader
    reader = bioformats.ImageReader(image_path)
    #compile all the z-stacks
    z_stack = []
    for z in range(size_z):
        plane = reader.read(z=z, t=0, rescale=False)
       # print("plane shape:")
        #print(plane.shape)
        z_stack.append(plane)
    # Convert list of 2D arrays to 3D numpy array
    z_stack = np.stack(z_stack, axis=0)  # Shape: (Z, Y, X, C)
    #print("zstack shape")
    #print(z_stack.shape)
    #spacing = (size)
    return z_stack, meta

def get_xyz_physical_size(metadata):
    pixels = metadata.image().Pixels
        # Extract physical sizes
    ##Auto assign a value of 1 if this parameter doesn't exist
    size_x = float(getattr(pixels, 'PhysicalSizeX', 1.0) or 1.0)
    size_y = float(getattr(pixels, 'PhysicalSizeY', 1.0) or 1.0)
    size_z = float(getattr(pixels, 'PhysicalSizeZ', 1.0) or 1.0)
    ##Auto assign AU (arbitrary units) if this parameter doesn't exist
    unit_x = str(getattr(pixels, 'PhysicalSizeXUnit', 'AU') or 'AU')
    unit_y = str(getattr(pixels, 'PhysicalSizeYUnit', 'AU') or 'AU')
    unit_z = str(getattr(pixels, 'PhysicalSizeZUnit', 'AU') or 'AU')
    unit_len = "NA"
    if (unit_x == unit_y == unit_z):
        unit_len = unit_x
    return(size_x,size_y,size_z,unit_len)

def get_xy_physical_size(metadata):
    pixels = metadata.image().Pixels
        # Extract physical sizes
    ##Auto assign a value of 1 if this parameter doesn't exist
    size_x = float(getattr(pixels, 'PhysicalSizeX', 1.0) or 1.0)
    size_y = float(getattr(pixels, 'PhysicalSizeY', 1.0) or 1.0)
    ##Auto assign AU (arbitrary units) if this parameter doesn't exist
    unit_x = str(getattr(pixels, 'PhysicalSizeXUnit', 'AU') or 'AU')
    unit_y = str(getattr(pixels, 'PhysicalSizeYUnit', 'AU') or 'AU')
    unit_len = "NA"
    if (unit_x == unit_y == unit_z):
        unit_len = unit_x
    return(size_x,size_y,unit_len)



def ROI_min_distances(ROI_stack,spacing = None, connectivity = 1):
    """
    For each pair of ROI, compute the minimal distance between the pixels that make up that ROI
    Convert to real world units if data available (important when voxels are not cubes)
    
    ROI_stack: int array
         0 = Background, other ints are ROI.
         Shape = (H,W) if 2D, (Z,H,W) if 3D
    spacing: tuple of voxel sizes.  Same dimensions as input array.  Default = (1,1) or (1,1,1)
    connectivity: Structuring element for boundary extraction (1 uses 4/6 connectivity style)

    Returns: dict{(a,b):distance (float)}
    """
    ROI_stack = np.asarray(ROI_stack) ##force the array type
    assert ROI_stack.ndim in (2,3) ##Only take 2D or 3D data
    ndim = ROI_stack.ndim
    spacing = np.asarray(spacing,float)

    ##determine the structure element used for erosion, based on 2D vs 3D structures
    if ndim == 2:
        struct_element = disk(connectivity)
    elif ndim == 3:
        struct_element = ball(connectivity)
    boundary_masks = {} #make a dict of masks.  For each roi, establish a mask of just the boundary points.  Converted to a list of points that is inserted into boundary_points.  For each ROI a list of points that are at the edge of the ROI
    boundary_points = {} #make a dict of lists.  For each ROI a list of points that are at the edge of the ROI, pulled from the masks above

    ##make a list of distinct masks
    ROIs = regionprops(ROI_stack)
    ROI_IDs = [ROI.label for ROI in ROIs]

    for ROI in ROIs:
        ROI_label = ROI.label
        ROI_mask = (ROI_stack == ROI_label)
        ROI_erosion = binary_erosion(ROI_mask, footprint = struct_element)
        ROI_boundary = ROI_mask &~ ROI_erosion # boundary is what's in the mask, but not the erosion
        ROI_boundary_coordinates = np.argwhere(ROI_boundary)
        if ROI_boundary_coordinates.size == 0:
            ROI_boundary_coordinates = np.argwhere(mask) #if the boundary is empty, make the boundary equal to the original mask.  This implies a very small ROI
        boundary_masks[ROI_label] = ROI_boundary ##assign the ROI boundary to the appropriate spot in the dict
        boundary_points[ROI_label] = ROI_boundary_coordinates.astype(float) * spacing ##assign the list of points to the appropriate spot in the dict
    
    ##for each ROI, make a kd-tree to organize the data:
    trees = {}
    for ROI_label, list_of_points in boundary_points.items():
        if len(boundary_points) > 2:
            trees[ROI_label] = KDTree(list_of_points)
        else:
            trees[ROI_label] = None  #if there's only 2 or fewer pixels, handle without trees:
    
    #for each combo of ROI, calculate the minimal distance
    results = {}
    num_ROI = len(ROI_IDs)
    for i in range(num_ROI):
        ROI_A = ROI_IDs[i]
        results[(ROI_A,ROI_A)] = 0
        for j in range(i+1,num_ROI):
            ROI_B = ROI_IDs[j]
            points_a, points_b = boundary_points[ROI_A],boundary_points[ROI_B]
            if trees[ROI_A] is not None and trees[ROI_B] is not None:
                if len(points_a) < len(points_b):
                    distances,_ = trees[ROI_B].query(points_a, k = 1, workers = -1) #make a list for each point in ROI_A, what's the minimal distance to a point in ROI_B
                    min_distance = float(np.min(distances)) #take the minimum of that list
                else:
                    distances,_ = trees[ROI_A].query(points_b, k = 1, workers = -1) #make a list for each point in ROI_B, what's the minimal distance to a point in ROI_A
                    min_distance = float(np.min(distances)) #take the minimum of that list
            else: #brute force, calculate distances for each pair of pixels.  Should only be used when both ROI_A and ROI_B are very small
                distances = []
                for point_a in points_a:
                    for point_b in points_b:
                        distances.append(np.linalg.norm(point_b-point_a))
                min_distance = float(np.min(distances))
            results[(ROI_A,ROI_B)] = min_distance
            results[(ROI_B,ROI_A)] = min_distance
    return results

def concatenate_csvs(directory, save_destination):
    csvs = [
        os.path.join(root, file)
        for root, _, files in os.walk(directory)
        if root != directory  # only include sub-directories
        for file in files
        if file.endswith('.csv')
    ]
    
    if not csvs:
        print("No CSV files found in sub-directories.")
        return
    
    concatenated_df = pd.concat((pd.read_csv(csv_file) for csv_file in csvs), ignore_index=True)
    output_path = os.path.join(directory, save_destination)
    concatenated_df.to_csv(output_path, index=False)  

def load_configuration(config_path: str) -> dict:
    """Load parameters from a JSON configuration file."""
    with open(config_path) as config_file:
        return json.load(config_file)
def validate_config(config: dict) -> None:
    """Validate the necessary configuration parameters."""
    if 'input_dir' not in config or  'output_dir' not in config or  'ROI_channel' not in config or  'file_extension' not in config:
        print("Error: 'input_dir', 'ROI_channel', 'file_extension' and 'output_dir' must be specified in the configuration file.")
        sys.exit(1)

def main(config_path: str) -> None:
    """Run puncta segmentation and label correction, integrating corrected labels as an extra channel."""
    config = load_configuration(config_path)
    
    print("Loaded configuration:")
    for key, value in config.items():
        print(f"{key}: {value}")
    
    input_dir = config['input_dir']
    output_dir = config['output_dir']
    ROI_channel = config['ROI_channel']
    file_extension = config['file_extension'] 
    
    # Start Java VM once
    javabridge.start_vm(class_path=bioformats.JARS, run_headless=True)
    logback.basic_config() 
    
    try:
        for root, _, files in os.walk(input_dir):
            print(f"root:{root}")
            #for file in (f for f in files if f.endswith(file_extension)):
            files = sorted(list((f for f in files if f.endswith(file_extension))))
            print(files)
            for file in tqdm(files, desc="Images being processed"):
                relative_path = os.path.relpath(root, input_dir)
                filepath = os.path.join(root,file)
                #try:
                ROI_output_dir = os.path.join(output_dir,"ROI_distances")
                os.makedirs(ROI_output_dir, exist_ok=True)
                file_prefix = os.path.splitext(file)[0]
                output_path = os.path.join(ROI_output_dir, relative_path)
                print(f"output_path:{output_path}")
                write_ROI_dist_file = os.path.join(output_path,file_prefix+'_ROI_distances.csv')
                if (os.path.exists(write_ROI_dist_file)):
                    print(f"the output {write_ROI_dist_file} already exists, not repeating the quantification.")
                    continue
                else:
                    #print(filepath)
                    #output_path = os.path.join(ROI_output_dir, relative_path)
                    os.makedirs(output_path, exist_ok=True)

                Tiff_stack, metadata = load_bioimage(filepath)
                if Tiff_stack.ndim == 3:
                    ROI_layer = Tiff_stack[:,:,ROI_channel]
                    spacing_all = get_xy_physical_size(metadata)
                    spacing = spacing_all[:-1]
                    unit = spacing_all[-1]

                elif Tiff_stack.ndim == 4:
                    ROI_layer = Tiff_stack[:,:,:,ROI_channel]
                    spacing_all = get_xyz_physical_size(metadata)
                    spacing = spacing_all[:-1]
                    unit = spacing_all[-1]
                print(f"spacing: {spacing}")
                distance_matrix = ROI_min_distances(ROI_layer,spacing,connectivity = 1)
                #print(distance_matrix)
                df = pd.DataFrame([(i,j,distance) for (i,j),distance in distance_matrix.items()], columns = ["ROI_I","ROI_J","distance"])
                matrix = df.pivot(index = "ROI_I",columns = "ROI_J", values = "distance")
                matrix = matrix.fillna(0)
                df['sample'] = file
                df.to_csv(write_ROI_dist_file)
        
        concatenate_csvs(output_dir,'ROI_distances.csv')    
    finally:
        javabridge.kill_vm()


if __name__ == "__main__":
        if len(sys.argv) < 2:
            print("Usage: python ROI_Distances.py <params.json>")
            sys.exit(1)
        main(sys.argv[1])