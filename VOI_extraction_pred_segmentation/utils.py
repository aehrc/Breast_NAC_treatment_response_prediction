import sys
import os
import numpy as np
import pandas as pd
from natsort import natsorted
import pickle
import SimpleITK as sitk
from scipy.ndimage import label
from openpyxl import load_workbook
import surface_distance
import skimage.measure
from skimage.measure import regionprops
from surface_distance import metrics
from surface_distance import compute_surface_distances
from sklearn.cluster import DBSCAN
import gc
from scipy.spatial.distance import pdist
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
    Extract an ROI of size 256x256x256 centered around the given center.
    If the extracted ROI is smaller, pad it to the desired size.
    
    :param image_array: The input numpy array from which to extract the ROI.
    :param center: A tuple representing the center (z, y, x) around which to extract the ROI.
    :param roi_size: Size of the ROI to extract (default is 256x256x256).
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
    
    # Step 4: Extract a 256x256x256 ROI around the center and pad if necessary
    # roi_size = (256, 256, 256)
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

def Hausdorff_dist (gt_mask, pred_mask, spacing, percentage):
    
    surface_distances = surface_distance.compute_surface_distances(
        gt_mask.astype('bool'), pred_mask.astype('bool'), spacing_mm=spacing)
    HD = metrics.compute_robust_hausdorff(surface_distances, percentage)
    
    return HD

def calculate_iou_dsc(pred_mask, gt_mask):
    # Calculate True Positive, False Positive, and False Negative
    tp = np.sum((pred_mask == 1) & (gt_mask == 1))
    fp = np.sum((pred_mask == 1) & (gt_mask == 0))
    fn = np.sum((pred_mask == 0) & (gt_mask == 1))
    
    # Calculate Intersection over Union
    if tp + fp + fn == 0:
        return 0.0  # Return 0 if both pred_mask and gt_mask are empty
    iou = tp / (tp + fp + fn)
    
    # Calculate Dice Coefficient
    if 2 * tp + fp + fn == 0:
        return 0.0  # Return 0 if both pred_mask and gt_mask are empty
    dsc = (2 * tp) / (2 * tp + fp + fn)
    
    return iou, dsc

def find_overlapping_regions(pred_mask, gt_mask):
    # Label connected components in pred_mask
    labeled_pred_mask, num_features = label(pred_mask)
    
    # Initialize an empty mask to store overlapping regions
    overlapping_regions = np.zeros_like(pred_mask)
    
    # Loop through each connected component and check for overlap with gt_mask
    for i in range(1, num_features + 1):
        component = (labeled_pred_mask == i)
        
        # Check if the component overlaps with gt_mask
        if np.any(component & (gt_mask == 1)):
            overlapping_regions += component
    
    return overlapping_regions

def calculate_metrics(pred_mask, gt_mask, spacing):
    tp = np.sum((pred_mask == 1) & (gt_mask == 1))
    tn = np.sum((pred_mask == 0) & (gt_mask == 0))
    fp = np.sum((pred_mask == 1) & (gt_mask == 0))
    fn = np.sum((pred_mask == 0) & (gt_mask == 1))
    new_spacing = spacing[::-1]
    # if tp + fp == 0 or tp + fn == 0:
    #     return 0.0
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)
        
    recall = tp / (tp + fn)
    
    if (precision + recall) == 0:
        f1 =  0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    
    # For binary masks, AP is the same as precision
    # ap = precision
    
    # Calculate Accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # Calculate Sensitivity
    sensitivity = tp / (tp + fn)
    
    # Calculate Specificity
    specificity = tn / (tn + fp)
        
    # dice similarity coefficience
    IOU, DSC = calculate_iou_dsc(pred_mask, gt_mask)
    # partial dice 
    pred_mask_overlap = find_overlapping_regions(pred_mask, gt_mask)
    IOU_partial, DSC_partial = calculate_iou_dsc(pred_mask_overlap, gt_mask)
    HD95 = Hausdorff_dist (gt_mask, pred_mask_overlap, new_spacing, 95)# Use the pred mask regions that overlap with the gt mask to calculate HD
    
    recall_instance_based, precision_instance_based = get_recall_and_precision(pred_mask, gt_mask)
    
    metrics = {'True positive': tp,
               'True negative': tn,
               'False positive': fp,
               'False negative': fn,
               'Precision': precision,
               'Precision instance based': precision_instance_based,
               'Recall': recall,
               'Recall instance based': recall_instance_based,
               'F1': f1,
               'Accuracy': accuracy,
               'Sensitivity': sensitivity,
               'Specificity': specificity,
               'Dice': DSC,
               'Partial DSC': DSC_partial,
               'IoU': IOU,
               'Partial IoU': IOU_partial,
                'HD95': HD95
               }
    
    return metrics

def merging_metrics(list_of_dicts):
    # Initialize an empty dictionary to hold the stacked values
    stacked_dict = {key: [] for key in list_of_dicts[0].keys()}
    
    # Stack the values together in lists for each key
    for d in list_of_dicts:
        for key, value in d.items():
            stacked_dict[key].append(value)
            
    return stacked_dict

def move_case_name_key(original_dict, key_to_move):
    # key_to_move = 'Case names'    
    # Create a new dictionary with the specified key first
    new_dict = {key_to_move: original_dict[key_to_move]}
    new_dict.update({k: v for k, v in original_dict.items() if k != key_to_move})
    
    return new_dict

def save_to_spreadsheet_DCE_DWI(DCE_Dict, DWIADC_Dict, save_path):
    
    df_dce = pd.DataFrame(move_case_name_key(move_case_name_key(DCE_Dict, 'Case alias'), 'Case names'))
    df_dwi = pd.DataFrame(move_case_name_key(move_case_name_key(DWIADC_Dict, 'Case alias'), 'Case names'))
    # Save DataFrame to an Excel spreadsheet
    # Save DataFrames to different sheets in the same Excel file
    with pd.ExcelWriter(save_path) as writer:
        df_dce.to_excel(writer, sheet_name='DCE', index=False)
        df_dwi.to_excel(writer, sheet_name='DWI', index=False)
        
def save_to_spreadsheet_DCE(DCE_Dict, save_path, sheetname='DCE'):
    
    df_dce = pd.DataFrame(move_case_name_key(move_case_name_key(DCE_Dict, 'Case alias'), 'Case names'))
   
    # Save DataFrame to an Excel spreadsheet
    # Save DataFrames to different sheets in the same Excel file
    with pd.ExcelWriter(save_path) as writer:
        df_dce.to_excel(writer, sheet_name=sheetname, index=False)
       
        
def save_to_spreadsheet_DWI(DWIADC_Dict, save_path, sheetname='DWI'):
      
    df_dwi = pd.DataFrame(move_case_name_key(move_case_name_key(DWIADC_Dict, 'Case alias'), 'Case names'))
    # Save DataFrame to an Excel spreadsheet
    # Save DataFrames to different sheets in the same Excel file
    with pd.ExcelWriter(save_path) as writer:
        
        df_dwi.to_excel(writer, sheet_name=sheetname, index=False)

def print_performance_metrics(metrics, workbook_name, sheet_name):
    
    # Load the workbook
    workbook = load_workbook(workbook_name)
    
    # Load a specific sheet by its name
    worksheet = workbook[sheet_name]
    
    # Write metrics to the Excel worksheet
    worksheet['T1'] = f"Average accuracy: {np.mean(metrics['Accuracy']):.2f}, Standard deviation: {np.std(metrics['Accuracy']):.2f}"
    worksheet['T2'] = f"Average sensitivity: {np.mean(metrics['Sensitivity']):.2f}, Standard deviation: {np.std(metrics['Sensitivity']):.2f}"
    worksheet['T3'] = f"Average specificity: {np.mean(metrics['Specificity']):.2f}, Standard deviation: {np.std(metrics['Specificity']):.2f}"
    worksheet['T4'] = f"Average precision: {np.mean(metrics['Precision']):.2f}, Standard deviation: {np.std(metrics['Precision']):.2f}"
    worksheet['T5'] = f"Average precision instance based: {np.mean(metrics['Precision instance based']):.2f}, Standard deviation: {np.std(metrics['Precision instance based']):.2f}"
    worksheet['T6'] = f"Average recall: {np.mean(metrics['Recall']):.2f}, Standard deviation: {np.std(metrics['Recall']):.2f}"
    worksheet['T7'] = f"Average Recall instance based: {np.mean(metrics['Recall instance based']):.2f}, Standard deviation: {np.std(metrics['Recall instance based']):.2f}"
    worksheet['T8'] = f"Average F1 score: {np.mean(metrics['F1']):.2f}, Standard deviation: {np.std(metrics['F1']):.2f}"
    worksheet['T9'] = f"Average dice: {np.mean(metrics['Dice']):.2f}, Standard deviation: {np.std(metrics['Dice']):.2f}"
    worksheet['T10'] = f"Average partial dice: {np.mean(metrics['Partial DSC']):.2f}, Standard deviation: {np.std(metrics['Partial DSC']):.2f}"
    worksheet['T11'] = f"Average IoU: {np.mean(metrics['IoU']):.2f}, Standard deviation: {np.std(metrics['IoU']):.2f}"
    worksheet['T12'] = f"Average partial IoU: {np.mean(metrics['Partial IoU']):.2f}, Standard deviation: {np.std(metrics['Partial IoU']):.2f}"
    
    # filtered_HD95_list = [x for x in metrics['HD95'] if not math.isinf(x)]# Need to filter inf cos there is no detection on some DWI images
    # worksheet['R11'] = f"Average HD95: {np.mean(filtered_HD95_list):.2f}, Standard deviation: {np.std(filtered_HD95_list):.2f}"
    
    workbook.save(workbook_name)
 
def get_nii_gz_file_names(files):
    nii_files = [file for file in files if '.nii.gz' in file]
    
    return nii_files
    
def get_new_list_mask_names(all_case_names, test_case_names, gt_folder, pred_folder, if_T2=False):
    all_gt_names = natsorted(os.listdir(gt_folder))
        
    all_pred_names = get_nii_gz_file_names(os.listdir(pred_folder))
    all_pred_names = [file for file in all_pred_names if file.endswith(".nii.gz")]    
    all_pred_names = natsorted(all_pred_names)
    
    test_case_names = natsorted(test_case_names)
    if len(all_case_names)>len(test_case_names) and if_T2==False:
        indices = [index for index, item in enumerate(all_case_names) if item not in test_case_names]    
        gt_names = [item for index, item in enumerate(all_gt_names) if index not in indices]
        pred_names = [item for index, item in enumerate(all_pred_names) if index not in indices]
    else:
        gt_names = all_gt_names
        pred_names = all_pred_names
   
    return gt_names, pred_names

def get_mask_names(gt_folder, pred_folder):
    gt_names = get_nii_gz_file_names(os.listdir(gt_folder))
    gt_names = natsorted(gt_names)
        
    pred_names = get_nii_gz_file_names(os.listdir(pred_folder))
    pred_names = [file for file in pred_names if file.endswith(".nii.gz")]    
    pred_names = natsorted(pred_names)
   
    return gt_names, pred_names

def read_nifti_image(image_path):
    image_sitk = sitk.ReadImage(os.path.join(image_path)) 
    image_np = sitk.GetArrayFromImage(image_sitk)
    # spacing = image_sitk.GetSpacing()
    
    return image_np, image_sitk
    
def group_ROIs_base_on_boundary_distance(FTV_ROI_labels, voxel_spacing):
        
    # Compute minimum boundary distances between regions
    num_regions = np.max(FTV_ROI_labels)
    min_distances = np.full((num_regions, num_regions), np.inf)
    np.fill_diagonal(min_distances, 0)
    
    for i in range(num_regions):
        for j in range(num_regions):
               
            # Create binary masks for each region
            region1_mask = (FTV_ROI_labels == i+1)
            region2_mask = (FTV_ROI_labels == j+1)
    
            # Compute surface distances between region1 and region2
            surface_distances = compute_surface_distances(region1_mask, region2_mask, spacing_mm=voxel_spacing)
            dist = np.hstack((surface_distances['distances_gt_to_pred'], surface_distances['distances_pred_to_gt']))
            dist = np.min(dist)
            # dist = cdist(region_boundaries[i], region_boundaries[j])  # Compute distances between all boundary points
            min_distances[i, j] = dist
            min_distances[j, i] = dist  # Symmetric matrix
            
            del region1_mask, region2_mask, dist
    
    # Apply DBSCAN clustering (eps: max distance for grouping, min_samples: 1 since we already labeled components)
    distance_threshold_mm = 5.0  # Adjust as needed
    clustering = DBSCAN(eps=distance_threshold_mm, min_samples=1, metric="precomputed").fit(min_distances)
    new_ROI_labels = np.zeros(FTV_ROI_labels.shape)
    # Print cluster assignments
    for i, cluster_id in enumerate(clustering.labels_):
        new_ROI_labels[FTV_ROI_labels==i+1] = cluster_id+1
        print(f"Region {i+1} -> Cluster {cluster_id}")
        
    del clustering
    gc.collect()
    return new_ROI_labels

def extract_3d_boundary(labeled_segmentation):
    """
    Extracts the 3D boundary coordinates of each tumor region using regionprops.

    Parameters:
    - segmentation (ndarray): 3D binary tumor segmentation mask.

    Returns:
    - boundary_coords_dict (dict): Dictionary mapping region index -> boundary (z, y, x) coordinates.
    """
    boundary_coords_dict = {}
     
    # Label different connected regions
    num_regions = np.max(labeled_segmentation).astype(np.uint8)

    for region_idx in range(1, num_regions + 1):
        region_mask = labeled_segmentation == region_idx  # Isolate the current tumor region

        # Extract region properties (including boundary points)
        props = regionprops(region_mask.astype(int))
        
        if props:
            # Extract coordinates of boundary pixels
            boundary_coords_dict[region_idx] = props[0].coords  # Already in (z, y, x) format
        
        del props
        gc.collect()
        
    return boundary_coords_dict

def compute_maximum_3d_diameter(boundary_coords, spacing):
    """
    Computes the longest Euclidean distance between 3D boundary points for each region.

    Parameters:
    - boundary_coords (dict): Dictionary of region index -> boundary coordinates.
    - spacing (tuple): (z_spacing, y_spacing, x_spacing) to convert voxel distances to mm.

    Returns:
    - max_diameters (dict): Dictionary of region index -> maximum tumor diameter in mm.
    """
    max_diameters = []

    for region_idx, coords in boundary_coords.items():
        if len(coords) < 2:
            max_diameters.append(0)  # No valid diameter if fewer than 2 points
            continue

        # Convert voxel coordinates to real-world distances using spacing
        spacing = np.array(spacing)  # Ensure spacing is a NumPy array
        coords_real = coords * spacing  # Convert voxel coordinates to real-world distances

        # Compute pairwise distances using real-world coordinates
        distance_matrix = pdist(coords_real, metric='euclidean')

        # Get the maximum distance (in mm)
        max_diameters.append(np.max(distance_matrix))
        
        del distance_matrix
        gc.collect()
        
    return max_diameters

def process_sitk_segmentation(segmentation, spacing):
    """
    Reads a segmentation from a SimpleITK NIfTI file and computes the maximum tumor diameter
    for each connected tumor region individually.

    Parameters:
    - seg_path (str): Path to the NIfTI segmentation file.

    Returns:
    - max_diameters (dict): Dictionary mapping region index -> maximum tumor diameter in mm.
    """
    # Extract 3D boundary points using regionprops
    boundary_coords_dict = extract_3d_boundary(segmentation)

    # Compute longest tumor diameter for each region
    max_diameters = compute_maximum_3d_diameter(boundary_coords_dict, spacing)

    return np.round(np.max(max_diameters)/10,1)

def compute_equivalent_diameter_from_volume(volume_mm3):
    """
    Converts a given tumor volume into an equivalent sphere diameter.

    Parameters:
    - volume_mm3 (float): Tumor volume in mm³.

    Returns:
    - equivalent_diameter_mm (float): Equivalent spherical tumor diameter in mm.
    """
    if volume_mm3 <= 0:
        return 0
    
    D = 2 * ((3 * volume_mm3) / (4 * np.pi)) ** (1/3)
    D_cm = np.round(D/10, 1)
    
    return D_cm

def compute_tumor_volume(segmentation, spacing):
    """
    Computes the tumor volume in mm³.

    Parameters:
    - segmentation (ndarray): 3D binary tumor segmentation mask.
    - spacing (tuple): (z_spacing, y_spacing, x_spacing) for real-world voxel size.

    Returns:
    - tumor_volume_mm3 (float): Tumor volume in mm³.
    """
    num_voxels = np.sum(segmentation > 0)  # Count all tumor voxels
    voxel_volume = np.prod(spacing)  # Compute volume of a single voxel

    tumor_volume_mm3 = num_voxels * voxel_volume  # Compute tumor volume in mm³

    return tumor_volume_mm3    

def downsample_sitk_image(sitk_image, scale_factor=0.5):
    """
    Downsamples a SimpleITK image by a given scale factor.
    
    Parameters:
    - sitk_image (SimpleITK.Image): The input image.
    - scale_factor (float): The factor by which to reduce image size (e.g., 0.5 for half-size).
    
    Returns:
    - downsampled_image (SimpleITK.Image): The downsampled image.
    """
    original_spacing = sitk_image.GetSpacing()  # Original voxel spacing
    original_size = np.array(sitk_image.GetSize(), dtype=np.int32)  # Original image size

    # Compute new spacing and size
    new_spacing = tuple([spacing / scale_factor for spacing in original_spacing])  # Increase voxel size
    new_size = tuple([int(size * scale_factor) for size in original_size])  # Reduce number of voxels

    # Resample the image
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetInterpolator(sitk.sitkLinear)  # Use linear interpolation for smooth downsampling
    resampler.SetOutputOrigin(sitk_image.GetOrigin())
    resampler.SetOutputDirection(sitk_image.GetDirection())

    downsampled_image = resampler.Execute(sitk_image)
    print("Downsampling complete!")
    return downsampled_image

def get_recall_and_precision(prediction, ground_truth):
    """
    Calculate the instance-level recall and precision for 3D volumes using connected component labeling.

    Parameters:
    - prediction (array_like): The predicted 3D binary volume.
    - ground_truth (array_like): The ground truth 3D binary volume.

    Returns:
    - tuple: (instance-level recall, instance-level precision)
    """
    # Label connected components in 3D
    prediction_labels = skimage.measure.label(prediction, connectivity=3)
    ground_truth_labels = skimage.measure.label(ground_truth, connectivity=3)

    # Calculate True Positives (TP)
    true_positives = 0
    for i in range(1, np.max(ground_truth_labels) + 1):
        ground_truth_instance = (ground_truth_labels == i)
        if np.any(prediction_labels[ground_truth_instance] > 0):
            true_positives += 1

    # Calculate False Negatives (FN)
    false_negatives = 0
    for i in range(1, np.max(ground_truth_labels) + 1):
        ground_truth_instance = (ground_truth_labels == i)
        if not np.any(prediction_labels[ground_truth_instance] > 0):
            false_negatives += 1

    # Calculate False Positives (FP)
    false_positives = 0
    for i in range(1, np.max(prediction_labels) + 1):
        prediction_instance = (prediction_labels == i)
        if not np.any(ground_truth_labels[prediction_instance] > 0):
            false_positives += 1

    num_instances_ground_truth = np.max(ground_truth_labels)
    num_instances_prediction = np.max(prediction_labels)

    if num_instances_ground_truth == 0:
        recall = 0  # Avoid division by zero if no instances in ground truth
    else:
        recall = true_positives / num_instances_ground_truth

    if num_instances_prediction == 0:
        precision = 0  # Avoid division by zero if no instances in prediction
    else:
        precision = true_positives / num_instances_prediction

    return (recall, precision)