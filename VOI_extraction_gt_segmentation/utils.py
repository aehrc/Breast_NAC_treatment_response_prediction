import os
import numpy as np
import SimpleITK as sitk
import argparse
from natsort import natsorted
import pandas as pd
import pickle
from skimage.morphology import ball
from scipy.ndimage import binary_dilation

def Dilation(mask, radius = 5):
    # Create a disk-shaped structuring element with a radius of 5
    structuring_element = ball(radius)
    
    # Apply binary dilation to expand the mask by 5 pixels
    expanded_mask = binary_dilation(mask, structure=structuring_element)
    
    return expanded_mask.astype(int)

def extract_image_id(directory):
    All_file_id = []
    for filename in os.listdir(directory):
        # Check if the file starts with 'breastDCE' and ends with '.nii.gz'
        if filename.startswith("breastDCE") and filename.endswith(".nii.gz"):
            parts = filename.split('_')
            
            new_filename = parts[0] + '_' + parts[1]
        
            All_file_id.append(new_filename)
        
    return natsorted(list(set(All_file_id)))

def get_bounding_box_coordinates(image_array):
    # Step 1: Convert SimpleITK image to a NumPy array
    # np_image = sitk.GetArrayFromImage(sitk_image)
    
    # Step 2: Find the non-zero (foreground) elements
    non_zero_coords = np.argwhere(image_array > 0)  # Assuming the thresholded region is > 0
    
    if non_zero_coords.size == 0:
        # Return a special value or None to indicate no bounding box is found
        return None
    
    # Step 3: Get the minimum and maximum coordinates along each axis
    # Bounding box coordinates in terms of (z, y, x)
    z_min, y_min, x_min = non_zero_coords.min(axis=0)
    z_max, y_max, x_max = non_zero_coords.max(axis=0)
    
    # Return bounding box as ((z_min, y_min, x_min), (z_max, y_max, x_max))
    return (z_min, y_min, x_min), (z_max, y_max, x_max)

def split_bounding_box(bounding_box):
    """
    This function splits a 3D bounding box into left and right halves along the x-axis.
    
    :param bounding_box: The bounding box coordinates ((z_min, y_min, x_min), (z_max, y_max, x_max)).
    :return: Two bounding boxes, one for the left and one for the right side.
    """
    (z_min, y_min, x_min), (z_max, y_max, x_max) = bounding_box

    # Calculate the midpoint on the x-axis
    x_mid = (x_min + x_max) // 2
    
    # Left bounding box: from x_min to x_mid
    left_bounding_box = ((z_min, y_min, x_min), (z_max, y_max, x_mid))
    
    # Right bounding box: from x_mid + 1 to x_max
    right_bounding_box = ((z_min, y_min, x_mid + 1), (z_max, y_max, x_max))
    
    return left_bounding_box, right_bounding_box

def get_bbox_from_image(image_array, bbox):
    
    image_bbox = image_array[bbox[0][0]:bbox[1][0]+1, bbox[0][1]:bbox[1][1]+1, bbox[0][2]:bbox[1][2]+1]
    
    return image_bbox

def calculate_physical_size(bbox, spacing):
    """
    Calculate the physical size of a bounding box in a 3D image.
    
    :param bbox: Bounding box coordinates ((z_min, y_min, x_min), (z_max, y_max, x_max)).
    :param spacing: Spacing of the image (spacing_z, spacing_y, spacing_x).
    :return: Physical size (physical_size_z, physical_size_y, physical_size_x).
    """
    (z_min, y_min, x_min), (z_max, y_max, x_max) = bbox
    spacing_x, spacing_y, spacing_z = spacing

    # Calculate size in voxel units
    size_x_voxels = x_max - x_min + 1
    size_y_voxels = y_max - y_min + 1
    size_z_voxels = z_max - z_min + 1

    # Calculate physical size
    physical_size_x = size_x_voxels * spacing_x
    physical_size_y = size_y_voxels * spacing_y
    physical_size_z = size_z_voxels * spacing_z

    return physical_size_z, physical_size_y, physical_size_x

def resample_to_spacing_1x1x1(image, spacing=(1.0, 1.0, 1.0), interpolation_method=sitk.sitkLinear):
    """
    Resample an image to 1x1x1 mm spacing.

    :param image: The input SimpleITK image to be resampled.
    :param spacing: Desired new spacing (default is 1x1x1 mm).
    :param interpolation_method: Interpolation method (e.g., sitk.sitkLinear, sitk.sitkNearestNeighbor).
    :return: Resampled SimpleITK image.
    """
    # Get original spacing and size
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    
    # Compute new size based on the new spacing
    new_size = [
        int(round(original_size[i] * (original_spacing[i] / spacing[i])))
        for i in range(3)
    ]
    
    # Set up resampler
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(spacing)
    resample.SetSize(new_size)
    resample.SetInterpolator(interpolation_method)
    
    # Preserve the original image's origin, direction, and pixel type
    resample.SetOutputOrigin(image.GetOrigin())
    resample.SetOutputDirection(image.GetDirection())
    resample.SetDefaultPixelValue(0)
    
    # Resample the image
    resampled_image = resample.Execute(image)
    
    return resampled_image

def restore_ori_size_probmap(pkl_path, probmap_path):
    prob_map_npz = np.load(probmap_path)
    prob_map = prob_map_npz['softmax'][1,:,:,:]
    # Open the .pkl file in binary read mode
    with open(pkl_path, 'rb') as file:
        # Load the data from the file
        pkl_data = pickle.load(file)
        
    if not np.array_equal(np.array(prob_map.shape),pkl_data['original_size_of_raw_data']):
        prob_array = np.zeros(pkl_data['original_size_of_raw_data'], dtype=np.float32)
        prob_array[pkl_data['crop_bbox'][0][0]:pkl_data['crop_bbox'][0][1], pkl_data['crop_bbox'][1][0]:pkl_data['crop_bbox'][1][1], pkl_data['crop_bbox'][2][0]:pkl_data['crop_bbox'][2][1]] = prob_map
    else:
        prob_array = prob_map.astype(np.float32)
        
    return prob_array

def calculate_center_of_bbox(bbox):
    """
    Calculate the center of a bounding box.
    
    :param bbox: A tuple containing ((z_min, y_min, x_min), (z_max, y_max, x_max)).
    :return: The center of the bounding box as a tuple (z_center, y_center, x_center).
    """
    (z_min, y_min, x_min), (z_max, y_max, x_max) = bbox
    z_center = (z_min + z_max) // 2
    y_center = (y_min + y_max) // 2
    x_center = (x_min + x_max) // 2
    return (z_center, y_center, x_center)

def extract_and_pad_roi(image_array, center, roi_size=(256, 256, 256), pad_value=0):
    """
    Extract an ROI centered around the given center.
    If the extracted ROI is smaller, pad it to the desired size.
    
    :param image_array: The input numpy array from which to extract the ROI.
    :param center: A tuple representing the center (z, y, x) around which to extract the ROI.
    :param roi_size: Size of the ROI to extract.
    :param pad_value: The value to use for padding (default is 0).
    :return: The extracted and padded ROI as a numpy array.
    """
    # Compute half the ROI size for easier calculations
    half_size = [s // 2 for s in roi_size]
    
    # Get the image dimensions
    z_size, y_size, x_size = image_array.shape
    
    # Calculate the ROI start and end coordinates (ensure they stay within image bounds)
    z_min = max(center[0] - half_size[0], 0)
    z_max = min(center[0] + half_size[0], z_size)
    
    y_min = max(center[1] - half_size[1], 0)
    y_max = min(center[1] + half_size[1], y_size)
    
    x_min = max(center[2] - half_size[2], 0)
    x_max = min(center[2] + half_size[2], x_size)
    
    # Extract the ROI from the image array
    extracted_roi = image_array[z_min:z_max, y_min:y_max, x_min:x_max]
    
    # Determine the current size of the extracted ROI
    current_size = extracted_roi.shape
    
    # Calculate the required padding for each axis (z, y, x)
    pad_z = (roi_size[0] - current_size[0]) // 2
    pad_y = (roi_size[1] - current_size[1]) // 2
    pad_x = (roi_size[2] - current_size[2]) // 2
    
    # Create the padding tuples ((before, after) for each axis)
    padding = [
        (max(pad_z, 0), roi_size[0] - current_size[0] - max(pad_z, 0)),
        (max(pad_y, 0), roi_size[1] - current_size[1] - max(pad_y, 0)),
        (max(pad_x, 0), roi_size[2] - current_size[2] - max(pad_x, 0))
    ]
    
    # Apply padding to the extracted ROI
    padded_roi = np.pad(extracted_roi, padding, mode='constant', constant_values=pad_value)
    
    return padded_roi

def extract_ROI_box(image_array, bbox, roi_size):
    # Step 3: Calculate the center of the bounding box
    center = calculate_center_of_bbox(bbox)
    
    # Step 4: Extract a ROI around the center and pad if necessary
    ROI = extract_and_pad_roi(image_array, center, roi_size, pad_value=0)
    
    return ROI

def save_image_with_spacing(image, output_path, spacing=(1.0, 1.0, 1.0), direction=(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0)):
    """
    Save the ROI image with specified spacing (default 1x1x1) and ignore other metadata.

    :param image_ROI: The ROI extracted as a numpy array.
    :param output_path: The file path to save the image.
    :param spacing: The spacing to set for the image (default is 1x1x1 mm).
    """
    # Convert the ROI back to a SimpleITK image
    image_sitk = sitk.GetImageFromArray(image)
    
    # Set the spacing to the desired value (default is 1x1x1)
    image_sitk.SetSpacing(spacing)
    image_sitk.SetDirection(direction)
    pseudo_origin = (0.0, 0.0, 0.0)
    image_sitk.SetOrigin(pseudo_origin)
    # Save the image to the specified path
    sitk.WriteImage(image_sitk, output_path)

def process_remaining_sequences(image_path, image_save_folder, image_save_name, left_bbox, right_bbox, seg_left_bbox, seg_right_bbox, roi_size, direction, interpolation_method=sitk.sitkLinear):
    
    if image_path.endswith(".nii.gz"):
        image_sitk = sitk.ReadImage(image_path)
        
    if image_path.endswith(".npz"):
        seg_binary_sitk = sitk.ReadImage(image_path.replace('.npz', '.nii.gz'))
        
        image_array = restore_ori_size_probmap(image_path.replace('.npz', '.pkl'), image_path)        
        image_sitk = sitk.GetImageFromArray(image_array)
        image_sitk.CopyInformation(seg_binary_sitk)
        
    resampled_image = resample_to_spacing_1x1x1(image_sitk, interpolation_method=interpolation_method)
    image_array = sitk.GetArrayFromImage(resampled_image)
    image_left = get_bbox_from_image(image_array, left_bbox) # left breast image  
    image_right = get_bbox_from_image(image_array, right_bbox)  # right breast image 
    
    save_left_folder =  os.path.join(image_save_folder, 'left')
    os.makedirs(save_left_folder, exist_ok=True)
    save_right_folder =  os.path.join(image_save_folder, 'right')
    os.makedirs(save_right_folder, exist_ok=True)
    
    if seg_left_bbox is not None:    
        image_ROI_left = extract_ROI_box(image_left, seg_left_bbox, roi_size)
        save_image_with_spacing(image_ROI_left, os.path.join(save_left_folder, image_save_name), spacing=(1.0, 1.0, 1.0), direction=direction)
        
    if seg_right_bbox is not None:
        image_ROI_right = extract_ROI_box(image_right, seg_right_bbox, roi_size)
        save_image_with_spacing(image_ROI_right, os.path.join(save_right_folder, image_save_name), spacing=(1.0, 1.0, 1.0), direction=direction)
    
      