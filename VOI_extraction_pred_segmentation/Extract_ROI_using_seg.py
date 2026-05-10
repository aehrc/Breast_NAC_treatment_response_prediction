import os
import numpy as np
import SimpleITK as sitk
import argparse
from natsort import natsorted
import pandas as pd
import pickle
import shutil
from skimage.measure import label
from utils import (extract_image_id, resample_to_spacing_1x1x1, 
                   get_bounding_box_coordinates, extract_ROI_box,save_image_with_spacing,
                   calculate_iou_dsc)
         
def extract_ROI(case_name, seg_ROI_sitk, DCE_image_folder_path, DWI_image_folder_path, DCE_seg_binary_sitk, DWI_seg_binary_sitk, roi_size, image_save_folder):      
    
    resampled_seg_ROI_sitk = resample_to_spacing_1x1x1(seg_ROI_sitk, interpolation_method=sitk.sitkNearestNeighbor)
    resampled_DCE_seg_binary_sitk = resample_to_spacing_1x1x1(DCE_seg_binary_sitk, interpolation_method=sitk.sitkNearestNeighbor)
    DCE_seg_binary_array = sitk.GetArrayFromImage(resampled_DCE_seg_binary_sitk)
    
    resampled_DWI_seg_binary_sitk = resample_to_spacing_1x1x1(DWI_seg_binary_sitk, interpolation_method=sitk.sitkNearestNeighbor)
    DWI_seg_binary_array = sitk.GetArrayFromImage(resampled_DWI_seg_binary_sitk)
    
    direction = resampled_seg_ROI_sitk.GetDirection()
   
    # # load the segmentation                
    resampled_seg_ROI = sitk.GetArrayFromImage(resampled_seg_ROI_sitk)
        
    seg_bbox_coord = get_bounding_box_coordinates(resampled_seg_ROI)
      
    DCE_seg_ROI = extract_ROI_box(DCE_seg_binary_array, seg_bbox_coord, roi_size)
    save_image_with_spacing(DCE_seg_ROI, os.path.join(image_save_folder, 'DCE_seg.nii.gz'), spacing=(1.0, 1.0, 1.0), direction=direction)
        
    DWIADC_seg_ROI = extract_ROI_box(DWI_seg_binary_array, seg_bbox_coord, roi_size)
    save_image_with_spacing(DWIADC_seg_ROI, os.path.join(image_save_folder, 'DWIADC_seg.nii.gz'), spacing=(1.0, 1.0, 1.0), direction=direction)
        
    # process the remaining DCE volumes
    DCE_volumes = ['0000', '0001', '0002']
    
    for DCE_volume_name in DCE_volumes:
        DCE_volume_path = os.path.join(DCE_image_folder_path, case_name+'_' + DCE_volume_name + '.nii.gz')
        
        image_save_name = 'DCE_' + DCE_volume_name + '.nii.gz'
        
        image_sitk = sitk.ReadImage(DCE_volume_path)
        resampled_image = resample_to_spacing_1x1x1(image_sitk, interpolation_method=sitk.sitkLinear)
        image_array = sitk.GetArrayFromImage(resampled_image)
        
        image_ROI = extract_ROI_box(image_array, seg_bbox_coord, roi_size)
        save_image_with_spacing(image_ROI, os.path.join(image_save_folder, image_save_name), spacing=(1.0, 1.0, 1.0), direction=direction)
            
    # process the DWI and ADC volumes 
    DWI_ADC_volumes = ['0000', '0001', '0002', '0003', '0004']
    
    for DWI_ADC_name in DWI_ADC_volumes:
        DWI_volume_path = os.path.join(DWI_image_folder_path, case_name.replace('DCE', 'DWIADC') + '_' + DWI_ADC_name + '.nii.gz')
        
        image_save_name = 'DWIADC_' + DWI_ADC_name + '.nii.gz'
        
        image_sitk = sitk.ReadImage(DWI_volume_path)
        resampled_image = resample_to_spacing_1x1x1(image_sitk, interpolation_method=sitk.sitkLinear)
        image_array = sitk.GetArrayFromImage(resampled_image)
        
        image_ROI = extract_ROI_box(image_array, seg_bbox_coord, roi_size)
        save_image_with_spacing(image_ROI, os.path.join(image_save_folder, image_save_name), spacing=(1.0, 1.0, 1.0), direction=direction)

def get_overlapping_regions(seg_binary_sitk, ROI_array):
    """
    Extracts all connected components in seg_binary_sitk that overlap with the boundingbox region of nonzero region in ROI_array.
    
    """
    seg_binary_array = sitk.GetArrayFromImage(seg_binary_sitk)
    # Step 1: Label connected components in array1
    labeled_array = label(seg_binary_array, connectivity=3)
        
    nonzero_coords = np.where(ROI_array > 0)
    
    if nonzero_coords[0].size == 0:  # If there is no ROI, return the original image
        print("No ROI in ROI_array.")
        return seg_binary_sitk

    z_min, z_max = nonzero_coords[0].min(), nonzero_coords[0].max()
    y_min, y_max = nonzero_coords[1].min(), nonzero_coords[1].max()
    x_min, x_max = nonzero_coords[2].min(), nonzero_coords[2].max()

    # Step 3: Create a binary bounding box mask (same size as ROI_array)
    bbox_mask = np.zeros_like(ROI_array, dtype=np.uint8)
    bbox_mask[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1] = 1  # Bounding box region set to 1

    # Step 2: Find which labels overlap with array2
    overlapping_labels = np.unique(labeled_array[bbox_mask > 0])  # Get labels that touch array2
    overlapping_labels = overlapping_labels[overlapping_labels > 0]
    # Step 3: Create a new array with only the overlapping components
    mask = np.isin(labeled_array, overlapping_labels)
    
    seg_binary_array_selected_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
    seg_binary_array_selected_sitk.CopyInformation(seg_binary_sitk)
    
    return seg_binary_array_selected_sitk
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_or_test', help='if it is for training or testing data',type=str, default='train')
    
    args = parser.parse_args()
    root_path = 'ROOT_PATH'
    if args.train_or_test == 'train': 
        
        DCE_image_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task003_breastDCE','imagesTr')
        DCE_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task003_breastDCE','labelsTr')
        DCE_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_results_small_DC_and_CE_loss','nnUNet','3d_fullres','Task003_breastDCE',
                                           'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1','cv_niftis_raw')
        
        DWI_image_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task006_breastDWIADCFTV','imagesTr')
        DWI_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_results_small_DC_and_CE_loss','nnUNet','3d_fullres','Task006_breastDWIADCFTV',
                                           'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1','cv_niftis_raw')
        DWI_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task006_breastDWIADCFTV','labelsTr')
        
        ROI_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_results_small_DC_and_CE_loss','nnUNet','3d_fullres','Task009_breastDCEFTVWTMROI',
                                           'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1','cv_niftis_selected')
        ROI_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task009_breastDCEFTVWTMROI','labelsTr')
        
    elif args.train_or_test == 'test': 
        
        DCE_image_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task003_breastDCE','imagesTs')
        DCE_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task003_breastDCE','labelsTs')
        DCE_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_prediction_small_DC_and_CE_loss','Task003_breastDCE')
        
        DWI_image_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task006_breastDWIADCFTV','imagesTs')
        DWI_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_prediction_small_DC_and_CE_loss','Task006_breastDWIADCFTV')
        DWI_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task006_breastDWIADCFTV','labelsTs')
        
        ROI_seg_folder_path = os.path.join(root_path,'dataset','nnUNet_prediction_small_DC_and_CE_loss','Task009_breastDCEFTVWTMROI_selected')
        ROI_gt_folder_path = os.path.join(root_path,'dataset','nnUNet_raw_data_base','nnUNet_raw_data','Task009_breastDCEFTVWTMROI','labelsTs')
        
       
    case_names = extract_image_id(DCE_image_folder_path)
    
    roi_size = (160, 160, 160)
    for i, case_name in enumerate(case_names):
        print(case_name)
        
        # read selected ROI segmentation label mask
        ROI_seg_path = os.path.join(ROI_seg_folder_path, case_name +'.nii.gz')
        ROI_seg_binary_sitk = sitk.ReadImage(ROI_seg_path)
        ROI_seg_labels = sitk.GetArrayFromImage(ROI_seg_binary_sitk).astype(np.uint8)
        
        ROI_gt_path = os.path.join(ROI_gt_folder_path, case_name +'.nii.gz')
        ROI_gt_binary_sitk = sitk.ReadImage(ROI_gt_path)
        ROI_gt = sitk.GetArrayFromImage(ROI_gt_binary_sitk)
        
        # read binary segmentation mask on DCE
        DCE_seg_pred_path = os.path.join(DCE_seg_folder_path, case_name +'.nii.gz')
        DCE_seg_pred_binary_sitk = sitk.ReadImage(DCE_seg_pred_path)
        DCE_seg_pred_binary_array = sitk.GetArrayFromImage(DCE_seg_pred_binary_sitk)
        
        # read binary ground truth segmentation mask on DCE
        DCE_seg_gt_path = os.path.join(DCE_gt_folder_path, case_name +'.nii.gz')
        DCE_seg_gt_path_sitk = sitk.ReadImage(DCE_seg_gt_path)
        DCE_seg_gt_path_array = sitk.GetArrayFromImage(DCE_seg_gt_path_sitk)
        
        # read binary segmentation mask on DWI
        DWI_seg_pred_path = os.path.join(DWI_seg_folder_path, case_name.replace('DCE', 'DWIADC') +'.nii.gz')
        DWI_seg_pred_binary_sitk = sitk.ReadImage(DWI_seg_pred_path)
        DWI_seg_pred_binary_array = sitk.GetArrayFromImage(DWI_seg_pred_binary_sitk)
        
        # read binary ground truth segmentation mask on DWI
        DWI_seg_gt_path = os.path.join(DWI_gt_folder_path, case_name.replace('DCE', 'DWIADC') +'.nii.gz')
        DWI_seg_gt_path_sitk = sitk.ReadImage(DWI_seg_gt_path)
        DWI_seg_gt_path_array = sitk.GetArrayFromImage(DWI_seg_gt_path_sitk)
                
        all_seg_label_index = list(range(1, np.max(ROI_seg_labels)+1))
        ROI_TP = []
        ROI_FP = []
        All_ROI_dice = []
        
        for j in all_seg_label_index:            
            _, dice = calculate_iou_dsc((ROI_seg_labels==j).astype(np.uint8), ROI_gt)           
            All_ROI_dice.append(dice)
                    
        if max(All_ROI_dice)!=0:
            '''
            There is overlap between the predicted ROI segmentation and the ground truth
            '''
            ROI_TP.append(All_ROI_dice.index(max(All_ROI_dice)) + 1) 
            ROI_FP = [n+1 for n, val in enumerate(All_ROI_dice) if val != max(All_ROI_dice)]
            
        else:
            '''
            There is no overlap between the predicted ROI segmentation and the ground truth
            '''
            ROI_FP = all_seg_label_index
                    
        print('List of TP ROI index: ', ROI_TP)
        print('List of FP ROI index: ', ROI_FP)
        
        
        if args.train_or_test=='train':            
            '''
            In training set, to ensure all cases has a FTV and WTM on DCE and DWI sequences, the ground truth contour is used if no segmentation prediction was generated on this case.
            '''
            if np.max(DCE_seg_pred_binary_array[ROI_seg_labels>0]) == 0:
                print('There is no lesion segmentation predicted on DCE.')
                DCE_seg_binary_sitk = DCE_seg_gt_path_sitk                    
            else:
                DCE_seg_binary_sitk = DCE_seg_pred_binary_sitk
                
            if np.max(DWI_seg_pred_binary_array[ROI_seg_labels>0]) == 0:
                print('There is no lesion segmentation predicted on DWIADC.')
                DWI_seg_binary_sitk = DWI_seg_gt_path_sitk                    
            else:
                DWI_seg_binary_sitk = DWI_seg_pred_binary_sitk
                
        else: 
            DCE_seg_binary_sitk = DCE_seg_pred_binary_sitk
            DWI_seg_binary_sitk = DWI_seg_pred_binary_sitk    
        
        if len(ROI_TP)!=1:
            
            print(f"There should be 1 TP ROI!!! Instead, there are {len(ROI_TP)} ROIs.")
            
            
        for n, index in enumerate(ROI_TP):
            
            image_save_folder = os.path.join(root_path,'dataset_for_classification_pred_seg', args.train_or_test, case_name.replace('DCE', ''), 'TP')
            # Check if the folder exists
            if os.path.exists(image_save_folder):
                # If it exists, delete the folder and its contents
                shutil.rmtree(image_save_folder)

            os.makedirs(image_save_folder, exist_ok=True)
            
            ROI = (ROI_seg_labels==index).astype(np.uint8)
            
            ROI_sitk = sitk.GetImageFromArray(ROI)
            
            ROI_sitk.CopyInformation(ROI_seg_binary_sitk)
            
            DCE_seg_binary_selected_sitk = get_overlapping_regions(DCE_seg_binary_sitk, ROI)
            DWI_seg_binary_selected_sitk = get_overlapping_regions(DWI_seg_binary_sitk, ROI)
                        
            extract_ROI(case_name, ROI_sitk, DCE_image_folder_path, DWI_image_folder_path, 
                        DCE_seg_binary_selected_sitk, DWI_seg_binary_selected_sitk, roi_size, image_save_folder)
            print('ROI extracted!')
            
        for n, index in enumerate(ROI_FP):
            
            image_save_folder = os.path.join(root_path,'dataset_for_classification_pred_seg', args.train_or_test, case_name.replace('DCE', ''), 'FP' + str(index))
            # Check if the folder exists
            if os.path.exists(image_save_folder):
                # If it exists, delete the folder and its contents
                shutil.rmtree(image_save_folder)

            os.makedirs(image_save_folder, exist_ok=True)
            
            ROI = (ROI_seg_labels==index).astype(np.uint8)
            
            ROI_sitk = sitk.GetImageFromArray(ROI)
            
            ROI_sitk.CopyInformation(ROI_seg_binary_sitk)
            
            DCE_seg_binary_selected_sitk = get_overlapping_regions(DCE_seg_binary_sitk, ROI)
            DWI_seg_binary_selected_sitk = get_overlapping_regions(DWI_seg_binary_sitk, ROI)
            
            extract_ROI(case_name, ROI_sitk, DCE_image_folder_path, DWI_image_folder_path, 
                        DCE_seg_binary_selected_sitk, DWI_seg_binary_selected_sitk, roi_size, image_save_folder)
            print('ROI extracted!')
                
        
        
        
    