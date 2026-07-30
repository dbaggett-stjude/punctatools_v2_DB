import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from itertools import combinations
from scipy.stats import mode, pearsonr, spearmanr
from sklearn.metrics import mutual_info_score
from skimage.measure import (
    intersection_coeff,
    label,
    manders_coloc_coeff,
    manders_overlap_coeff,
    marching_cubes,
    mesh_surface_area,
    regionprops,
    regionprops_table,
)
from tqdm import tqdm

from punctatools.config import QuantificationConfig

try:
    import javabridge
    import bioformats
    from bioformats import logback
    from bioformats.omexml import OMEXML
    _HAS_BIOFORMATS = True
except ImportError:
    _HAS_BIOFORMATS = False


class _TiffPixelsMeta:
    """Lightweight stand-in for OMEXML Pixels so get_xyz_physical_size works."""

    def __init__(self, size_x, size_y, size_z, unit):
        self.PhysicalSizeX = size_x
        self.PhysicalSizeY = size_y
        self.PhysicalSizeZ = size_z
        self.PhysicalSizeXUnit = unit
        self.PhysicalSizeYUnit = unit
        self.PhysicalSizeZUnit = unit


class _TiffImageMeta:
    def __init__(self, pixels):
        self.Pixels = pixels


class _TiffMeta:
    """Minimal metadata adapter matching the OMEXML interface used here."""

    def __init__(self, pixels_meta):
        self._image_meta = _TiffImageMeta(pixels_meta)

    def image(self):
        return self._image_meta


def _load_bioimage_tifffile(image_path):
    """Load an image and extract metadata using tifffile (no Java required)."""
    with tiff.TiffFile(str(image_path)) as tf:
        data = tf.asarray()
        tags = tf.pages[0].tags

        x_res = tags.get("XResolution")
        y_res = tags.get("YResolution")
        size_x = 1.0
        size_y = 1.0
        if x_res is not None:
            num, den = x_res.value
            if num > 0:
                size_x = den / num
        if y_res is not None:
            num, den = y_res.value
            if num > 0:
                size_y = den / num

        size_z = 1.0
        unit = "AU"
        desc_tag = tags.get("ImageDescription")
        if desc_tag is not None:
            desc = desc_tag.value
            spacing_m = re.search(r"spacing=([\d.]+)", desc)
            if spacing_m:
                size_z = float(spacing_m.group(1))
            unit_m = re.search(r"unit=(\w+)", desc)
            if unit_m:
                unit = unit_m.group(1)

    if data.ndim == 4:
        z, c, h, w = data.shape
        data = np.transpose(data, (0, 2, 3, 1))  # (Z, C, Y, X) -> (Z, Y, X, C)
    elif data.ndim == 3:
        data = data[..., np.newaxis]  # (Z, Y, X) -> (Z, Y, X, 1)

    meta = _TiffMeta(_TiffPixelsMeta(size_x, size_y, size_z, unit))
    return data, meta


def _load_bioimage_bioformats(image_path):
    """Load an image and extract metadata using python-bioformats (requires Java)."""
    ome_xml = bioformats.get_omexml_metadata(image_path)
    meta = OMEXML(ome_xml)
    size_z = meta.image().Pixels.SizeZ
    reader = bioformats.ImageReader(image_path)
    z_stack = []
    for z in range(size_z):
        plane = reader.read(z=z, t=0, rescale=False)
        z_stack.append(plane)
    z_stack = np.stack(z_stack, axis=0)  # Shape: (Z, Y, X, C)
    return z_stack, meta

def ensure_list_of_int(x):
    if isinstance(x, int):
        return [x]
    elif isinstance(x, (list, tuple, set)):
        return [int(i) for i in x]
    else:
        return [int(x)]



def set_ROI_quant_params(config: QuantificationConfig, num_ch: int):
    """read the input dictionary and extract the needed values for quantification"""
    """supply default values if not present in the json, or if improperly formatted"""
    default_ch_names = ["ch_" + str(ch) for ch in range(num_ch)]
    defaults = {
        'file_extension' : config.file_extension,
        'intensity_chs' : list(config.intensity_chs),
        'ROI_chs' : list(config.ROI_chs),
        'sub_ROI_chs' : list(config.sub_ROI_chs),
        'ch_names' : list(config.ch_names or default_ch_names),
        ##I built this in in case the code wasn't processing fast enough, but turns out it was unnecissary
        #'parallel_quantification':False,
        'n_jobs':8,
        'ROI_vol' : True,
        'ROI_ch_intensity': True,
        'ROI_position' : True,
        'ROI_sub_ROI_count': True,
        'ROI_sub_ROI_total_volume':True,
        'ROI_sub_ROI_avg_volume':True,
        'ROI_sub_ROI_intensity_in_out':True,
        'ROI_SA' : True,
        'ROI_MI':False,
        'ROI_Overlap' :True,
        'ROI_PCC' : True,
        'ROI_SCC' : True,
        'ROI_sub_ROI_PCC': True,
        'ROI_overlap':True,
        'ROI_contiguous_check':False,
        'sub_ROI_reports' : True,
        'sub_ROI_ch_intensity':True,
        'sub_ROI_vol':True,
        'sub_ROI_position':True,
        'sub_ROI_SA':True,
        'sub_ROI_PCC':True,
        'sub_ROI_SCC':True,
        'sub_ROI_MI':False,
        'sub_ROI_contiguous_check': True
        }
    ##assume that the first N intensity channels correspond to the ROI mask, where N is the # of ROI chs
    ##assume the next M correspond to submasks, where M is the # of sub_ROI_chs
    default_submask_int_chs = range(num_ch)[len(defaults['ROI_chs']):len(defaults['ROI_chs'])+len(defaults['sub_ROI_chs'])]
    defaults['sub_ROI_intensity_chs']=default_submask_int_chs
    ##update from the json file only if the key is in defaults.  This should prevent errors of extra or missing values (beyond the absolutely essential)
    defaults.update({k: v for k, v in config.options.items() if k in defaults})
    ##force the parameters that require multiple channels (overlap, PCC, etc.) to be false if there aren't enough channels
    if len(defaults['intensity_chs']) < 2:
        for key in ['ROI_MI',"ROI_PCC","sub_ROI_PCC","sub_ROI_MI"]:
            defaults[key] = False
    ##Overlap calculations require at least two sets of masks
    if len(defaults['sub_ROI_chs']) < 2:
        for key in ["ROI_MCC","ROI_MOC","ROI_overlap"]:
            defaults[key] = False
    if len(defaults['ch_names']) != num_ch:
        print("the number of channel names provided does not match the number of channels, providing default names:")
        print(default_ch_names)
        defaults['ch_names'] = default_ch_names
    if defaults['ROI_Overlap']:
        ##if the pairnings don't exist, create an empty list
        if 'paired_int_sub_ROI_chs' not in defaults or not defaults['paired_int_sub_ROI_chs']:
            defaults['paired_int_sub_ROI_chs'] = []
        ##if there isn't a pairing for each sub_ROI_ch, print a note and assign defaults
        sub_ROI_pairs = [t[1] for t in defaults['paired_int_sub_ROI_chs']]
        #print(f"sub ROI pairs: {sub_ROI_pairs}")
        #print(f"sub_ROI_chs: {defaults['sub_ROI_chs']}")
        if set(sub_ROI_pairs) != set(defaults['sub_ROI_chs']):
            #print("Mander's correlation coefficients requires sub_ROI_masks to be paired with intensity masks")
            #print("Setting default pairings, assuming batching intensity chs start with the second intensity channel:")
            defaults['paired_int_sub_ROI_chs'] = []
            ##assume the first channel is for ROI determination, not Sub ROI masking
            ##if this is not true, it should be set in the json file
            i = 1
            for sub_ROI_ch in defaults['sub_ROI_chs']:
                defaults['paired_int_sub_ROI_chs'].append((i,sub_ROI_ch))
                i += 1 
            #print('here are the default pairings:')
            #for pair in defaults['paired_int_sub_ROI_chs']:
                #print(pair)                
    return(defaults)


def load_bioimage(image_path):
    """Load an image and its metadata.

    Uses python-bioformats when available (supports proprietary microscope
    formats).  Falls back to tifffile for TIFF / OME-TIFF files.
    """
    if _HAS_BIOFORMATS and javabridge.get_env() is not None:
        return _load_bioimage_bioformats(str(image_path))
    return _load_bioimage_tifffile(str(image_path))
    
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




def mi_in_roi(regionmask, intensity_image, ch1, ch2, bins=32):
    ##Calculate Mutual Information, using sklearn.metrics methods
    ##not recommended for small datasets, I.E. puncta.  Cells probably OK though.
    a = intensity_image[..., ch1][regionmask]
    b = intensity_image[..., ch2][regionmask]
    if len(a) < 2:
        return np.nan
    hist_2d, _, _ = np.histogram2d(a, b, bins=bins)
    return mutual_info_score(None, None, contingency=hist_2d)

def count_unique_labels(regionmask, intensity_image, mask_ch):
    masks = intensity_image[..., mask_ch][regionmask]
    return len(np.unique(masks[masks > 0]))

def count_mask_voxels(regionmask, intensity_image, mask_ch):
    masks = intensity_image[..., mask_ch]
    return np.sum((masks > 0) & regionmask)

def avg_intensity_in_mask(regionmask, intensity_image, intensity_ch, mask_ch, inside=True):
    mask = intensity_image[..., mask_ch]
    intensity = intensity_image[..., intensity_ch]
    
    sel = (mask > 0) if inside else (mask == 0)
    sel_mask = regionmask & sel
    vals = intensity[sel_mask]
    return np.mean(vals) if vals.size else np.nan

def percentile_intensity_value_in_roi(regionmask,intensity_image,intensity_ch,per):
    values = intensity_image[...,intensity_ch][regionmask]
    return(np.percentile(values,per))

def pcc_in_roi(regionmask, intensity_image, ch1, ch2):
    #print('region mask shape in pcc calc: ', regionmask.shape)
    #print('intensity image shape in PCC calc:',intensity_image.shape)
    a = intensity_image[..., ch1][regionmask]
    a = a.astype(np.float64)
    b = intensity_image[..., ch2][regionmask]
    b = b.astype(np.float64)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return (np.nan, np.nan)
    else:
        return pearsonr(a, b)
    
def pcc_in_sub_roi(regionmask, intensity_image, ch1, ch2, sub_ROI_ch):

    # Create composite mask: pixels inside regionmask and nonzero in sub_ROI_ch
    sub_roi_mask = intensity_image[..., sub_ROI_ch] != 0
    final_mask = regionmask & sub_roi_mask

    # Extract pixel values from ch1 and ch2 in the valid mask
    a = intensity_image[..., ch1][final_mask]
    a = a.astype(np.float64)
    b = intensity_image[..., ch2][final_mask]
    b = b.astype(np.float64)

    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return (np.nan,np.nan)
    return pearsonr(a, b)

def scc_in_roi(regionmask, intensity_image, ch1, ch2):
    #print('region mask shape in pcc calc: ', regionmask.shape)
    #print('intensity image shape in PCC calc:',intensity_image.shape)
    a = intensity_image[..., ch1][regionmask]
    b = intensity_image[..., ch2][regionmask]
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return (np.nan, np.nan)
    else:
        return spearmanr(a, b)

def manders_coloc(ch1_intensity,mask1,name1,ch2_intensity,mask2,name2,ROI_mask,ROI_name):
    #make binary versions of mask 1 & 2 for use in the MCC
    ch1_intensity = ch1_intensity.astype(np.float64)
    ch2_intensity = ch2_intensity.astype(np.float64)
    binary_mask1 = mask1 > 0 
    binary_mask2 = mask2 > 0
    mcc1_name = f"{ROI_name}_MCC_{name2}_in_{name1}"
    mcc1_value = manders_coloc_coeff(ch1_intensity,binary_mask2,ROI_mask)
    mcc2_name = f"{ROI_name}_MCC_{name1}_in_{name2}"
    mcc2_value = manders_coloc_coeff(ch2_intensity,binary_mask1,ROI_mask)
    moc_name = f"{ROI_name}_MOC_{name1}_vs_{name2}"
    moc_value = manders_overlap_coeff(ch1_intensity,ch2_intensity,ROI_mask)
    intersect_name_1 = f"{ROI_name}_frac_{name1}_overlapped_by_{name2}"
    intersection_value_1 = intersection_coeff(binary_mask1,binary_mask2,ROI_mask)
    intersect_name_2 = f"{ROI_name}_frac_{name2}_overlapped_by_{name1}"
    intersection_value_2 = intersection_coeff(binary_mask2,binary_mask1,ROI_mask)
    return mcc1_value, mcc1_name, mcc2_value, mcc2_name, moc_value, moc_name, intersect_name_1, intersection_value_1, intersect_name_2, intersection_value_2



def compute_surface_area(region,voxel_size = (1,1,1)):
    """
    Compute the surface area of a labeled 3D region using skimage's mesh_surface_area.
    voxel_size is (z,y,x) ordering of 
    """
    mask = np.pad(region.image, 1, mode='constant')  # pad to ensure full surface is captured
    verts, faces, _, _ = marching_cubes(mask, spacing = voxel_size, level=0.5)
    return mesh_surface_area(verts, faces)

def is_label_contiguous_3d(label_image, label_id, connectivity=2):
    """
    Check if a specific label in a 3D labeled image is a single connected component.

    Parameters
    ----------
    label_image : ndarray, shape (Z, Y, X)
        Labeled image.
    label_id : int
        The label to check for contiguity.
    connectivity : int, optional
        Connectivity for labeling (1 = faces-only, 2 = faces+edges+corners).

    Returns
    -------
    is_contiguous : bool
        True if the label forms a single connected component, False otherwise.
    """
    mask = (label_image == label_id)
    if not np.any(mask):
        raise ValueError(f"Label {label_id} not found in the image.")
    
    connected = label(mask, connectivity=connectivity)
    return len(np.unique(connected)) - 1 == 1  # subtract background 0

def calc_extra_ROI_properties(ROI_layer,Full_Image,params,df_values,ROI_ch,metadata):
    """
    

    Parameters
    ----------
    ROI_layer : numpy.array
        a single channel layer denoting ROI, where each unique value is a ROI
    Full_Image : numpy.array
        a multi-channel image that includes raw intensity data, ROI, sub_roi, and potentially other channels.
        designations for channels should be in params
    params : dict
        User-defined parameters that specify channel assignments, requested calculations, and other relevant information.
    df_values : pandas dataframe
        An existing dataframe with regionprops_table-generated values for various parameters of ROI.
        values of additional parameters will be added to this dataframe.
    ROI_ch:
        the channel of the Full image that pertains to the ROI in question
    metadata : OMEXML
        the metadata returned from reading in the OMEXML data via python-bioformats
        contains useful information such as voxel spacing
    Returns
    -------
    df_extra: pandas dataframe that has data for the requested parameters for each unique label.

    """
    ROI_ch_name = params['ch_names'][ROI_ch]
    regions = regionprops(ROI_layer)
    voxel_x, voxel_y, voxel_z, voxel_len_unit = get_xyz_physical_size(metadata)
    voxel_vol = voxel_x * voxel_y * voxel_z
    for region in regions:
        z0, y0, x0, z1, y1, x1 = region.bbox
        ##mask is a BINARY (0 or 1) mask of THE BOUNDED region
        ##useful for just sending the bounding box to functions, and hopefully speed up processes.
        ROI_mask = region.image
        label_id = region.label
        
        #print(f"ROI: {label_id}")
        ##to go with the mask, make a cropped region of the Full image (intensities)
        cropped_region = Full_Image[z0:z1, y0:y1, x0:x1, :] 
        if params['ROI_vol']:
            ROI_vol_unit = df_values.loc[df_values['label'] == label_id, 'area'] * voxel_vol
            ROI_vol_unit_colname = ROI_ch_name + '_volume_' + voxel_len_unit + '^3'
            df_values.loc[df_values['label'] == label_id, ROI_vol_unit_colname] = ROI_vol_unit
        
        if params['ROI_ch_intensity']:    
            for intensity_ch in params['intensity_chs']:
                ch_name = params['ch_names'][intensity_ch]
                colname_min = ROI_ch_name + '_minimum_'+ch_name+'_intensity'
                value_min = percentile_intensity_value_in_roi(ROI_mask,cropped_region,intensity_ch,0)
                df_values.loc[df_values['label'] == label_id, colname_min] =value_min
                colname_25per = ROI_ch_name + '_25th_percentile_'+ch_name+'_intensity'
                value_25per = percentile_intensity_value_in_roi(ROI_mask,cropped_region,intensity_ch,25)
                df_values.loc[df_values['label'] == label_id, colname_25per] = value_25per
                colname_median = ROI_ch_name + '_median_'+ch_name+'_intensity'
                value_median = percentile_intensity_value_in_roi(ROI_mask,cropped_region,intensity_ch,50)
                df_values.loc[df_values['label'] == label_id, colname_median] = value_median
                colname_75per = ROI_ch_name + '_75th_percentile_'+ch_name+'_intensity'
                value_75per = percentile_intensity_value_in_roi(ROI_mask,cropped_region,intensity_ch,75)
                df_values.loc[df_values['label'] == label_id, colname_75per] = value_75per
                colname_max = ROI_ch_name + '_max_'+ch_name+'_intensity'
                value_max = percentile_intensity_value_in_roi(ROI_mask,cropped_region,intensity_ch,100)
                df_values.loc[df_values['label'] == label_id, colname_max] = value_max
                                         
        if params['ROI_SA']:
            SA = compute_surface_area(region,voxel_size = (voxel_z,voxel_y,voxel_x))
            SA_colname = ROI_ch_name + '_surface_area_' + voxel_len_unit + "^3"
            df_values.loc[df_values['label'] == label_id, SA_colname] = SA
        if params['ROI_sub_ROI_count']:
            for sub_ROI_ch in params['sub_ROI_chs']:
                ##Assign column name based on the names of the sub_roi and the ROI channels
                count_colname = ROI_ch_name + '_number_of_'+params['ch_names'][sub_ROI_ch]
                ##Count the number of unique values in the region
                count_num = count_unique_labels(ROI_mask, cropped_region, sub_ROI_ch)
                ##Assign to the dataframe
                df_values.loc[df_values['label'] == label_id, count_colname] = count_num
        
        if params['ROI_sub_ROI_total_volume']:
            for sub_ROI_ch in params['sub_ROI_chs']:
                ##Assign column name based on the names of the sub_roi and the ROI channels
                total_vol_vox_colname = ROI_ch_name + '_total_'+params['ch_names'][sub_ROI_ch]+'volume_vox'
                ##Count the number of unique values in the region
                total_num_voxels = count_mask_voxels(ROI_mask, cropped_region, sub_ROI_ch)
                ##multiply by the voxel volume to get a measurement with units
                vol_w_unit_colname =ROI_ch_name + '_total_'+params['ch_names'][sub_ROI_ch]+'_volume_' + voxel_len_unit+"^3"
                total_vol_w_unit_value = total_num_voxels * voxel_vol
                ##Assign to the dataframe
                df_values.loc[df_values['label'] == label_id, total_vol_vox_colname] = total_num_voxels
                df_values.loc[df_values['label'] == label_id, vol_w_unit_colname] = total_vol_w_unit_value
        
        if params['ROI_sub_ROI_avg_volume']:
            for sub_ROI_ch in params['sub_ROI_chs']:
                ##check if the # and total_vol puncta data already exists, and use it or if it doesn't exist, calculate it
                count_colname = ROI_ch_name + '_number_of_' + params['ch_names'][sub_ROI_ch]
                if count_colname in df_values.columns:
                    num_sub_ROIs = df_values.loc[df_values['label'] == label_id, count_colname]
                else:
                    num_sub_ROIs = count_unique_labels(ROI_mask, cropped_region, sub_ROI_ch)
                total_vol_vox_colname = ROI_ch_name + '_total_'+params['ch_names'][sub_ROI_ch]+'_volume_vox'
                if total_vol_vox_colname in df_values.columns:
                    total_vol_submasks = df_values.loc[df_values['label'] == label_id, total_vol_vox_colname]
                else:
                    total_vol_submasks = count_mask_voxels(ROI_mask, cropped_region, sub_ROI_ch)
                ##avg volume = total/#
                avg_vol_per_submask = total_vol_submasks / num_sub_ROIs
                avg_vol_per_submask_colname = ROI_ch_name + '_avg_'+params['ch_names'][sub_ROI_ch]+'_volume_vox'
                avg_vol_per_submask_unit = avg_vol_per_submask * voxel_vol
                avg_vol_per_submask_unit_colname = ROI_ch_name + '_avg_'+params['ch_names'][sub_ROI_ch]+'_volume_' + voxel_len_unit+"^3"
                ##assign the values to the dataframe
                df_values.loc[df_values['label'] == label_id, avg_vol_per_submask_colname] = avg_vol_per_submask
                df_values.loc[df_values['label'] == label_id, avg_vol_per_submask_unit_colname] = avg_vol_per_submask_unit
        
        if params['ROI_sub_ROI_intensity_in_out']:
            for sub_ROI_ch in params['sub_ROI_chs']:
                for intensity_ch in params['intensity_chs']:
                    sub_ROI_name = params['ch_names'][sub_ROI_ch]
                    intensity_ch_name = params['ch_names'][intensity_ch]
                    in_colname = f"{ROI_ch_name}_avg_{intensity_ch_name}_intensity_in_{sub_ROI_name}"
                    out_colname = f"{ROI_ch_name}_avg_{intensity_ch_name}_intensity_outside_of_{sub_ROI_name}"
                    in_val = avg_intensity_in_mask(ROI_mask, cropped_region, intensity_ch, sub_ROI_ch, inside=True)
                    out_val = avg_intensity_in_mask(ROI_mask, cropped_region, intensity_ch, sub_ROI_ch, inside=False)
                    ##assign the values to the dataframe
                    df_values.loc[df_values['label'] == label_id, in_colname] = in_val
                    df_values.loc[df_values['label'] == label_id, out_colname] = out_val
                    
        if params['ROI_contiguous_check']:
            contiguous_colname = f"{ROI_ch_name}_contiguity_check"
            df_values.loc[df_values['label'] == label_id, contiguous_colname] = is_label_contiguous_3d(cropped_region[:,:,:, ROI_ch], label_id, connectivity=1)
                    
        if params['ROI_Overlap']:
            ch_combos = list(combinations(params['paired_int_sub_ROI_chs'],2))
            for tuple1,tuple2 in ch_combos:
                #print(f"intensity_ch_1:{tuple1[0]}")
                ##establish the array of the intensity from the cropped region image object
                ch1_intensity = cropped_region[:,:,:,tuple1[0]]
                ##establish the array of the mask from the cropped region image object
                #print(f"mask_ch_1:{tuple1[1]}")
                mask1 = cropped_region[:,:,:,tuple1[1]]
                ##Pull the name of the channel from the ch_names list
                name1 = params['ch_names'][tuple1[0]]
                ##establish the array of the intensity from the cropped region image object
                
                #print(f"intensity_ch_2:{tuple2[0]}")
                ch2_intensity = cropped_region[:,:,:,tuple2[0]]
                ##establish the array of the mask from the cropped region image object
                #print(f"mask_ch_2:{tuple2[1]}")
                mask2 = cropped_region[:,:,:,tuple2[1]]
                ##Pull the name of the channel from the ch_names list
                name2 = params['ch_names'][tuple2[0]]
                mcc1_value, mcc1_name, mcc2_value, mcc2_name, moc_value, moc_name , inter_name_1, inter_value_1, inter_name_2, inter_value_2= manders_coloc(ch1_intensity,mask1,name1,ch2_intensity,mask2,name2,ROI_mask,ROI_ch_name)
                df_values.loc[df_values['label'] == label_id, mcc1_name] = mcc1_value
                df_values.loc[df_values['label'] == label_id, mcc2_name] = mcc2_value
                df_values.loc[df_values['label'] == label_id, moc_name] = moc_value
                df_values.loc[df_values['label'] == label_id, inter_name_1] = inter_value_1
                df_values.loc[df_values['label'] == label_id, inter_name_2] = inter_value_2
                    
            
        if params['ROI_PCC']:
            intensity_chs = params['intensity_chs']
            ch_combos = list(combinations(intensity_chs,2))
            for ch1,ch2 in ch_combos:
                colname_pcc = f'{ROI_ch_name}_PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]
                colname_p_value = f'{ROI_ch_name}_PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]+'_p_value'
                PCC,p_value = pcc_in_roi(ROI_mask, cropped_region, ch1, ch2)
                df_values.loc[df_values['label'] == label_id, colname_pcc] = PCC
                df_values.loc[df_values['label'] == label_id, colname_p_value] = p_value
                
        if params['ROI_SCC']:
            intensity_chs = params['intensity_chs']
            ch_combos = list(combinations(intensity_chs,2))
            for ch1,ch2 in ch_combos:
                colname_scc = f'{ROI_ch_name}_SCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]
                colname_p_value = f'{ROI_ch_name}_SCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]+'_p_value'
                SCC,p_value = scc_in_roi(ROI_mask, cropped_region, ch1, ch2)
                df_values.loc[df_values['label'] == label_id, colname_scc] = SCC
                df_values.loc[df_values['label'] == label_id, colname_p_value] = p_value
                
        if params['ROI_sub_ROI_PCC']:
            for sub_ROI_ch in params['sub_ROI_chs']:
                sub_ROI_name = params['ch_names'][sub_ROI_ch]
                ch_combos = list(combinations(intensity_chs,2))
                for ch1,ch2 in ch_combos:
                    colname_pcc = f'{ROI_ch_name}_PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2] +'_in_' + sub_ROI_name
                    colname_p_value = f'{ROI_ch_name}_PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2] +'_in_' + sub_ROI_name+'_p_value'
                    PCC,p_value = pcc_in_sub_roi(ROI_mask, cropped_region, ch1, ch2, sub_ROI_ch)
                    df_values.loc[df_values['label'] == label_id, colname_pcc] = PCC
                    df_values.loc[df_values['label'] == label_id, colname_p_value] = p_value
                    
    return df_values
    
def calc_extra_sub_ROI_properties(sub_ROI_layer,Full_Image,params,df_values,sub_ROI_ch,metadata):
    """
    

    Parameters
    ----------
    sub_ROI_layer : numpy.array
        a single channel layer denoting sub_ROI, where each unique value is a sub_ROI specific to that channel
        NOTE there can be sub_ROI with the same label if they're on different channels'
    Full_Image : numpy.array
        a multi-channel image that includes raw intensity data, ROI, sub_roi, and potentially other channels.
        designations for channels should be in params
    params : dict
        User-defined parameters that specify channel assignments, requested calculations, and other relevant information.
    df_values : pandas dataframe
        An existing dataframe with regionprops_table-generated values for various parameters of sub_ROI.
        values of additional parameters will be added to this dataframe.
    sub_ROI_ch:
        the channel of the Full image that pertains to the sub_ROI in question
    metadata : OMEXML
        the metadata returned from reading in the OMEXML data via python-bioformats
        contains useful information such as voxel spacing
    Returns
    -------
    df_extra: pandas dataframe that has data for the requested parameters for each unique label.

    """
    #sub_ROI_ch_name = params['ch_names'][sub_ROI_ch]
    regions = regionprops(sub_ROI_layer)
    voxel_x, voxel_y, voxel_z, voxel_len_unit = get_xyz_physical_size(metadata)
    voxel_vol = voxel_x * voxel_y * voxel_z
    for region in regions:
        z0, y0, x0, z1, y1, x1 = region.bbox
        
        mask = region.image
        label_id = region.label
        #print(f"ROI: {label_id}")
        cropped_region = Full_Image[z0:z1, y0:y1, x0:x1, :] 
        ##assign each sub_roi to a ROI using the mode value in the given channel
        if params['sub_ROI_position']:
            ROI_chs = params['ROI_chs']
            for ROI_ch in ROI_chs:
                ROI_ch_name = params['ch_names'][ROI_ch]
                ROI_vals = cropped_region[:,:,:,ROI_ch]
                ROI_values = ROI_vals[mask>0]
                ROI_mode, count = mode(ROI_values)
                df_values.loc[df_values['label']==label_id,ROI_ch_name] = ROI_mode
        if params['sub_ROI_vol']:
            sub_ROI_vol_unit = df_values.loc[df_values['label'] == label_id, 'area'] * voxel_vol
            sub_ROI_vol_unit_colname = 'volume_' + voxel_len_unit + '^3'
            df_values.loc[df_values['label'] == label_id, sub_ROI_vol_unit_colname] = sub_ROI_vol_unit
            
                                         
        if params['sub_ROI_SA']:
            SA = compute_surface_area(region,voxel_size = (voxel_z,voxel_y,voxel_x))
            SA_colname = 'surface_area_' + voxel_len_unit + "^2"
            df_values.loc[df_values['label'] == label_id, SA_colname] = SA
            
        
        if params['sub_ROI_contiguous_check']:
            contiguous_colname = "contiguity_check"
            df_values.loc[df_values['label'] == label_id, contiguous_colname] = is_label_contiguous_3d(cropped_region[:,:,:, sub_ROI_ch], label_id, connectivity=1)

        if params['sub_ROI_PCC']:
            intensity_chs = params['intensity_chs']
            ch_combos = list(combinations(intensity_chs,2))
            for ch1,ch2 in ch_combos:
                colname_pcc = 'PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]
                colname_p_value = 'PCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]+'_p_value'
                PCC,p_value = pcc_in_roi(mask, cropped_region, ch1, ch2)
                df_values.loc[df_values['label'] == label_id, colname_pcc] = PCC
                df_values.loc[df_values['label'] == label_id, colname_p_value] = p_value
        
        if params['sub_ROI_SCC']:
            intensity_chs = params['intensity_chs']
            ch_combos = list(combinations(intensity_chs,2))
            for ch1,ch2 in ch_combos:
                colname_pcc = 'SCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]
                colname_p_value = 'SCC_'+params['ch_names'][ch1]+'_vs_'+params['ch_names'][ch2]+'_p_value'
                SCC,p_value = scc_in_roi(mask, cropped_region, ch1, ch2)
                df_values.loc[df_values['label'] == label_id, colname_pcc] = SCC
                df_values.loc[df_values['label'] == label_id, colname_p_value] = p_value
                
            
                
    return df_values    
    
    
    
def set_ROI_regionprops_properties(params:dict,ROI_ch,num_ch):
    """

    Parameters
    ----------
    params : dict
        a parameter defined by the input json file, will supply defaults if missing values..

    Returns
    -------
    basic_ROI_properties:list
        a list of terms to be fed into scikit.image.regionproperties_table
        denotes which calculations are to be done
        set up so computationally expensive calculations can be avoided if unneeded
        
    """
    ##generate a list of properties to request from regionprops
    ##this list should ONLY include properties that are pre-defined in regionprops
    ##always include the 'label' property, as it will identify the ROI in question
    properties = ['label']
    extra_properties = []
    ROI_ch_name = params['ch_names'][ROI_ch]
    prop_colnames = [('label', 'label')]
    intensity_chs = ensure_list_of_int(params['intensity_chs'])
    if  params['ROI_vol']:
        properties.append('area')
        prop_colnames.append(('area',ROI_ch_name + "_num_voxels"))
    if  params['ROI_position']:
        properties.append('centroid')
        prop_colnames.append(('centroid-2',ROI_ch_name + '_x'))
        prop_colnames.append(('centroid-1',ROI_ch_name + '_y'))
        prop_colnames.append(('centroid-0',ROI_ch_name + '_z'))
    if params['ROI_ch_intensity']:
        properties.append('intensity_mean')
        for ch in intensity_chs:
            prop_colnames.append(('intensity_mean-'+str(ch),ROI_ch_name + "_mean_"+params['ch_names'][ch]+'_intensity'))
        
    return properties, prop_colnames, extra_properties

def set_sub_ROI_regionprops_properties(params:dict,sub_ROI_ch,num_ch):
    """

    Parameters
    ----------
    params : dict
        a parameter defined by the input json file, will supply defaults if missing values..

    Returns
    -------
    basic_ROI_properties:list
        a list of terms to be fed into scikit.image.regionproperties_table
        denotes which calculations are to be done
        set up so computationally expensive calculations can be avoided if unneeded
        
    """
    ##generate a list of properties to request from regionprops
    ##this list should ONLY include properties that are pre-defined in regionprops
    ##always include the 'label' property, as it will identify the ROI in question
    properties = ['label']
    extra_properties = []
    prop_colnames = [('label', 'label')]
    intensity_chs = ensure_list_of_int(params['intensity_chs'])
    
    if  params['sub_ROI_vol']:
        properties.append('area')
        prop_colnames.append(('area',"num_voxels"))
    if  params['ROI_position']:
        properties.append('centroid')
        prop_colnames.append(('centroid-2','x'))
        prop_colnames.append(('centroid-1','y'))
        prop_colnames.append(('centroid-0','z'))
    if params['sub_ROI_ch_intensity']:
        properties.append('intensity_mean')
        for ch in intensity_chs:
            prop_colnames.append(('intensity_mean-'+str(ch),params['ch_names'][ch]+'_avg_value'))
        
    return properties, prop_colnames, extra_properties
    
def calculate_BG(ROI_layer, full_image, params):
    """
    calculate the background intensity values for each image, with standard deviation

    Parameters
    ----------
    ROI_layer : image
        DESCRIPTION.
    full_image : image 
    of raw intensity values, should be same size as ROI_layer
        DESCRIPTION.
    params : dict
        the dictionary of parameters used in this program.  contains information on channel names.

    Returns
    -------
    avg_bg_intensities : list of tuples
        a list of tuples, each contianing a bg value (mean, sd, sem), and corresponding name

    

    """
    intensity_layers = ensure_list_of_int(params['intensity_chs'])
    values = []
    for intensity_layer in intensity_layers:
        layer_name = params['ch_names'][intensity_layer]
        intensity_stack = full_image[:,:,:,intensity_layer]
        bg_values = intensity_stack[ROI_layer == 0]
        mean_BG = np.mean(bg_values)
        mean_colname = f"avg_{layer_name}_background_value"
        values.append((mean_BG,mean_colname))
        BG_SD = np.std(bg_values)
        SD_colname = f"avg_{layer_name}_background_SD"
        values.append((BG_SD,SD_colname))
        BG_SEM = np.std(bg_values) / np.sqrt(len(bg_values))
        SEM_colname = f"avg_{layer_name}_background_SEM"
        values.append((BG_SEM,SEM_colname))
    return values
        
        
        
        
        
        
def quantify_ROI_in_img(image,metadata,params:dict,num_ch):
    """
    quantify an image that has aleady been laoded using the bioformats importer
    associated metadata is also derived from the bioformats importer
    params contains all of the relevant parameters for quantification

    Parameters
    ----------
    image: np.array
        Image in the form of an numpy array dataset (read with python-bioformats).
        Should include the original data, cell segmentation, and puncta segmentation.
    metadata: bioformats.omexml.OMEXML
        the omexml data that contains info on pixel resolution and other useful stats
        also read via python-bioformats
    params: a dict of parameters with default values that are overridden by the argv[1] .json values

    Returns
    -------
    roi_quants : pd.DataFrame
        Statistics per individual cell/nucleus.
    puncta_quant : pd.DataFrame
        Statistics per individual punctum.
        Optional  Depends on if json values request individal puncta stats
    """
    ##Get the ROI channels from the params dict
    df_quants = pd.DataFrame(columns = ['label'])
    for ROI_ch in params['ROI_chs']:
        ##specify the ROI and intensity layers for quantification
        ROI_layer = image[...,ROI_ch]
        intensity_chs = image[...,ensure_list_of_int(params['intensity_chs'])]
        #calculate the background values for each intensity channel
        #for intensity_ch in params['intensity_chs']:
        # Assuming `image` is a 4D array of shape (Z, Y, X, C)
        # Compute region properties
        quantification_list, rename_list, extra_properties_list = set_ROI_regionprops_properties(params,ROI_ch,num_ch)
        #print(f"quantifications requested for each ROI: {quantification_list}")
        basic_props = regionprops_table(
           ROI_layer,
           intensity_image = intensity_chs,
           properties=quantification_list
           )
        #print("basic properties calculated:")
        # Convert to DataFrame
        df_basic = pd.DataFrame(basic_props)
        for value in calculate_BG(ROI_layer, image, params):
            df_basic[value[1]] = value[0]
        rename_dict = dict(rename_list)
        ##add in the extra quantifications
        df_extra = calc_extra_ROI_properties(ROI_layer,image,params,df_basic,ROI_ch,metadata)
        ##Fix the column names
        df_extra.rename(columns = rename_dict, inplace = True)
        df_quants = df_quants.merge(df_extra,on = 'label', how = 'outer')
    return(df_quants)


def quantify_sub_ROI_in_img(image,metadata,params:dict,num_ch):
    df_quants = pd.DataFrame(columns = ['label','sub_ROI_type'])
    for sub_ROI_ch in params['sub_ROI_chs']:
        sub_ROI_layer = image[...,sub_ROI_ch]
        intensity_chs = image[...,ensure_list_of_int(params['intensity_chs'])]
        quantification_list, rename_list, extra_properties_list = set_sub_ROI_regionprops_properties(params,sub_ROI_ch,num_ch)
        basic_props = regionprops_table(
           sub_ROI_layer,
           intensity_image = intensity_chs,
           properties=quantification_list
           )
        df_basic = pd.DataFrame(basic_props)
        df_basic['sub_ROI_type'] = params['ch_names'][sub_ROI_ch]
        df_extra = calc_extra_sub_ROI_properties(sub_ROI_layer,image,params,df_basic,sub_ROI_ch,metadata)
        #df_basic = pd.merge(df_basic,df_extra,on = ['label'], how = 'outer')
        rename_dict = dict(rename_list)
        df_extra.rename(columns = rename_dict, inplace = True)
        df_quants = pd.concat([df_extra,df_quants], ignore_index=True)
        #df_quants = pd.merge(df_quants,df_basic,on = ['label','sub_ROI_type'], how = 'outer')
    return(df_quants)
        
def concatenate_csvs(directory: Path, save_destination: str):
    csvs = [
        Path(root) / file
        for root, _, files in os.walk(directory)
        if Path(root) != directory
        for file in files
        if file.endswith('.csv')
    ]
    if not csvs:
        print("No CSV files found in sub-directories.")
        return
    concatenated_df = pd.concat((pd.read_csv(csv_file) for csv_file in csvs), ignore_index=True)
    output_path = directory / save_destination
    concatenated_df.to_csv(output_path, index=False)   
    
       
    
def run_quantification(config_path: Path) -> None:
    with open(config_path) as config_file:
        config_data = json.load(config_file)
    quant_config = QuantificationConfig.from_mapping(config_data)
    input_dir = quant_config.input_dir
    output_dir = quant_config.output_dir
    file_extension = quant_config.file_extension

    use_bioformats = _HAS_BIOFORMATS
    if use_bioformats:
        javabridge.start_vm(class_path=bioformats.JARS, run_headless=True)
        logback.basic_config()
    try:
        params_cache = None
        for root, _, files in os.walk(input_dir):
            files = sorted(f for f in files if f.endswith(file_extension))
            for file in tqdm(files, desc="Images being processed"):
                root_path = Path(root)
                relative_path = root_path.relative_to(input_dir)
                filepath = root_path / file
                roi_output_dir = output_dir / "ROI_quantifications" / relative_path
                roi_output_dir.mkdir(parents=True, exist_ok=True)
                output_path = roi_output_dir
                write_ROI_file = output_path / f"{Path(file).stem}_ROI_quants.csv"
                if write_ROI_file.exists():
                    print(f"the output {write_ROI_file} already exists, not repeating the quantification.")
                    continue
                condition = output_path.name
                loaded_img, loaded_meta = load_bioimage(str(filepath))
                num_ch = loaded_img.shape[3]
                quant_params = set_ROI_quant_params(quant_config, num_ch)
                params_cache = quant_params
                ROI_img_data = quantify_ROI_in_img(loaded_img, loaded_meta, quant_params, num_ch)
                ROI_img_data['condition'] = condition
                ROI_img_data['image_path'] = str(filepath)
                ROI_img_data['sample'] = Path(file).stem
                ROI_img_data.to_csv(write_ROI_file, index=False)
                if quant_params['sub_ROI_reports']:
                    sub_ROI_output_dir = output_dir / "sub_ROI_quantifications" / relative_path
                    sub_ROI_output_dir.mkdir(parents=True, exist_ok=True)
                    write_sub_ROI_file = sub_ROI_output_dir / f"{Path(file).stem}_sub_ROI_quants.csv"
                    sub_ROI_img_data = quantify_sub_ROI_in_img(loaded_img, loaded_meta, quant_params, num_ch)
                    sub_ROI_img_data['condition'] = condition
                    sub_ROI_img_data['image_path'] = str(filepath)
                    sub_ROI_img_data['sample'] = Path(file).stem
                    sub_ROI_img_data.to_csv(write_sub_ROI_file, index=False)
        ROI_output_dir = output_dir / "ROI_quantifications"
        concatenate_csvs(ROI_output_dir, 'ROI_quants.csv')
        if params_cache and params_cache['sub_ROI_reports']:
            sub_ROI_output_dir = output_dir / "sub_ROI_quantifications"
            concatenate_csvs(sub_ROI_output_dir, 'sub_ROI_quants.csv')
    finally:
        if use_bioformats:
            javabridge.kill_vm()
