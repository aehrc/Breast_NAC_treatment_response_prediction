import os
import numpy as np
import SimpleITK as sitk
import argparse
import pandas as pd
import shutil
from utils import (extract_image_id, resample_to_spacing_1x1x1,
                   get_bounding_box_coordinates, extract_ROI_box,save_image_with_spacing)
         
        
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_or_test', help='if it is for training or testing data',type=str, default='train')
    parser.add_argument('--DCE_image_folder_path', help='the path of the DCE image folder',type=str, default='MedNeXt_dataset_root_path/dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/imagesTr/')
    parser.add_argument('--DCE_gt_folder_path', help='the path of the DCE segmentation groundtruth folder',type=str, default='MedNeXt_dataset_root_path/dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/labelsTr/')
    parser.add_argument('--DWI_image_folder_path', help='the path of the DWI&ADC image folder',type=str, default='MedNeXt_dataset_root_path/dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/imagesTr/')
    parser.add_argument('--DWI_gt_folder_path', help='the path of the DWI&ADC segmentation groundtruth folder',type=str, default='MedNeXt_dataset_root_path/dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/labelsTr/')
        
    args = parser.parse_args()
    
    root_path = 'ROOT_PATH'
    DCE_image_folder_path = args.DCE_image_folder_path
    DCE_gt_folder_path = args.DCE_gt_folder_path
    DWI_image_folder_path = args.DWI_image_folder_path
    DWI_gt_folder_path = args.DWI_gt_folder_path
   
    case_names = extract_image_id(DCE_image_folder_path)
    
    roi_size = (160, 160, 160)
    for i, case_name in enumerate(case_names):
        print(case_name)
        # read image
        image_path = os.path.join(DCE_image_folder_path, case_name+'_0000.nii.gz')
        image_sitk = sitk.ReadImage(image_path)
        # read binary segmentation mask
        DCE_seg_path = os.path.join(DCE_gt_folder_path, case_name+'.nii.gz')
        DCE_seg_binary_sitk = sitk.ReadImage(DCE_seg_path)
        
        DWI_seg_path = os.path.join(DWI_gt_folder_path, case_name.replace('DCE', 'DWIADC')+'.nii.gz')
        DWI_seg_binary_sitk = sitk.ReadImage(DWI_seg_path)
                
        # Resample original image (e.g., MRI, CT) using linear interpolation
        resampled_image = resample_to_spacing_1x1x1(image_sitk, interpolation_method=sitk.sitkLinear)
        # sitk.WriteImage(resampled_image, 'resampled_image.nii.gz')
        direction = resampled_image.GetDirection()
        # Resample segmentation mask using nearest-neighbor interpolation to preserve labels
        resampled_DCE_segmentation = resample_to_spacing_1x1x1(DCE_seg_binary_sitk, interpolation_method=sitk.sitkNearestNeighbor)
        
        resampled_DWI_segmentation = resample_to_spacing_1x1x1(DWI_seg_binary_sitk, interpolation_method=sitk.sitkNearestNeighbor)
                 
        # load the segmentation                
        DCE_seg_binary_array = sitk.GetArrayFromImage(resampled_DCE_segmentation)
        DWI_seg_binary_array = sitk.GetArrayFromImage(resampled_DWI_segmentation)
        
        seg_binary_array = DCE_seg_binary_array + DWI_seg_binary_array
        seg_bbox_coord = get_bounding_box_coordinates(seg_binary_array)
        
        image_save_folder = os.path.join(root_path,'save_path/dataset_for_classification_gt_seg', args.train_or_test, case_name.replace('DCE', ''))
        # Check if the folder exists
        if os.path.exists(image_save_folder):
            # If it exists, delete the folder and its contents
            shutil.rmtree(image_save_folder)

        os.makedirs(image_save_folder, exist_ok=True)
        
        DCE_seg_ROI = extract_ROI_box(DCE_seg_binary_array, seg_bbox_coord, roi_size)
        save_image_with_spacing(DCE_seg_ROI, os.path.join(image_save_folder, 'DCE_gt.nii.gz'), spacing=(1.0, 1.0, 1.0), direction=direction)
                
        DWIADC_seg_ROI = extract_ROI_box(DWI_seg_binary_array, seg_bbox_coord, roi_size)
        save_image_with_spacing(DWIADC_seg_ROI, os.path.join(image_save_folder, 'DWIADC_gt.nii.gz'), spacing=(1.0, 1.0, 1.0), direction=direction)
            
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
            
            
            
      
        
        