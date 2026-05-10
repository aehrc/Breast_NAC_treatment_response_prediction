import sys
import os
import numpy as np
import pandas as pd
from natsort import natsorted
import SimpleITK as sitk
from skimage.measure import label
import argparse
from utils import get_mask_names, read_nifti_image, group_ROIs_base_on_boundary_distance
        
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()    
    parser.add_argument('--train_or_test', help='if precessing train or test prediction', default='train', type=str)
    
    args = parser.parse_args()
    root = 'ROOT_PATH'
    
    if args.train_or_test=='test':
        
        test_case_spreadsheet = os.path.join(root,'segmentation_data_partition','test_cases.xlsx')
        case_names = natsorted(pd.read_excel(test_case_spreadsheet, sheet_name='test')['Cases'].tolist())
        
        FTV_ROI_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task009_breastDCEFTVWTMROI', 'labelsTs')    
        FTV_ROI_pred_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task009_breastDCEFTVWTMROI')
        
        DCE_SEG_gt_folder = os.path.join(root,  'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task003_breastDCE', 'labelsTs') 
        DCE_SEG_probmap_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task003_breastDCE_probmap')
        DCE_SEG_pred_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task003_breastDCE')
        
        DWIADC_SEG_gt_folder = os.path.join(root,  'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task006_breastDWIADCFTV', 'labelsTs') 
        DWIADC_SEG_probmap_folder = os.path.join(root,  'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task006_breastDWIADCFTV_probmap')
        DWIADC_SEG_pred_folder = os.path.join(root,  'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task006_breastDWIADCFTV')
        
        ROI_selected_save_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task009_breastDCEFTVWTMROI_selected')
        
    else: 
        
        train_case_spreadsheet = os.path.join(root,'segmentation_data_partition', 'Case_partition.xlsx') 
        case_names = natsorted(pd.read_excel(train_case_spreadsheet, sheet_name='Train0')['Cases'].tolist() + pd.read_excel(train_case_spreadsheet, sheet_name='Val0')['Cases'].tolist())
    
        FTV_ROI_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task009_breastDCEFTVWTMROI', 'labelsTr')    
        FTV_ROI_pred_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task009_breastDCEFTVWTMROI', 
                                           'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'cv_niftis_raw')
        
        DCE_SEG_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task003_breastDCE', 'labelsTr') 
        DCE_SEG_probmap_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task003_breastDCE',
                                              'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'val_sweep_probmap')
        DCE_SEG_pred_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task003_breastDCE',
                                              'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'cv_niftis_raw')
        
        DWIADC_SEG_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task006_breastDWIADCFTV', 'labelsTr') 
        DWIADC_SEG_probmap_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task006_breastDWIADCFTV',
                                                 'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'val_sweep_probmap')
        DWIADC_SEG_pred_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task006_breastDWIADCFTV', 
                                              'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'cv_niftis_raw')
    
        ROI_selected_save_folder = os.path.join(root, 'dataset', 'nnUNet_results_small_DC_and_CE_loss', 'nnUNet', '3d_fullres', 'Task009_breastDCEFTVWTMROI', 
                                           'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1', 'cv_niftis_selected')
            
    DCE_gt_names, DCE_pred_names = get_mask_names( DCE_SEG_gt_folder, DCE_SEG_probmap_folder)
    DWIADC_gt_names, DWIADC_pred_names = get_mask_names( DWIADC_SEG_gt_folder, DWIADC_SEG_probmap_folder)
    FTV_gt_names, FTV_pred_names = get_mask_names( FTV_ROI_gt_folder, FTV_ROI_pred_folder)
    assert len(case_names) == len(FTV_pred_names) == len(DCE_pred_names) == len(DWIADC_pred_names)        
    os.makedirs(ROI_selected_save_folder, exist_ok=True)
    
    for n, case_name in enumerate(case_names):
       
        FTV_ROI_seg, FTV_ROI_seg_sitk = read_nifti_image(os.path.join(FTV_ROI_pred_folder, FTV_pred_names[n]))
        FTV_ROI_labels = label(FTV_ROI_seg, connectivity=3)
        
        FTV_ROI_gt, _ = read_nifti_image(os.path.join(FTV_ROI_gt_folder, FTV_gt_names[n]))
        
        num_ROIs = np.max(FTV_ROI_labels)
        voxel_spacing = np.array(FTV_ROI_seg_sitk.GetSpacing())  # (X, Y, Z) in sitk
        voxel_spacing = voxel_spacing[::-1]  # Convert to (Z, Y, X) to match numpy array order
        
        if num_ROIs>1:
            print(DCE_gt_names[n])
            print("Number of ROIs:", num_ROIs)
            FTV_ROI_labels = group_ROIs_base_on_boundary_distance(FTV_ROI_labels, voxel_spacing)
            num_ROIs = np.max(FTV_ROI_labels).astype(np.int16)
            print("Number of ROIs after merging by distance:", num_ROIs)
        # get the label index of predicted ROI inside the groundtruth vs outside ground truth
               
        if num_ROIs>0:
            print(DCE_gt_names[n], 'start to merge based on probability')
            
            DCE_SEG_probmap, _ = read_nifti_image(os.path.join(DCE_SEG_probmap_folder, DCE_pred_names[n]))    
            DCE_seg, _ = read_nifti_image(os.path.join(DCE_SEG_pred_folder, DCE_pred_names[n]))
            
            DWIADC_SEG_probmap, _ = read_nifti_image(os.path.join(DWIADC_SEG_probmap_folder, DWIADC_pred_names[n]))   
            DWIADC_seg, _ = read_nifti_image(os.path.join(DWIADC_SEG_pred_folder, DWIADC_pred_names[n]))
                       
            FTV_ROI_labels_temp = FTV_ROI_labels.copy()
            for i in range(num_ROIs):
                print("Index of ROIs:", i+1)
                
                max_prob_DCE = np.max(np.uint8(FTV_ROI_labels == i+1)*DCE_SEG_probmap)
               
                print('Max probability in this region on DCE prediction is: ', max_prob_DCE)
                max_prob_DWIADC = np.max(np.uint8(FTV_ROI_labels == i+1)*DWIADC_SEG_probmap)
               
                print('Max probability in this region on DWIADC prediction is: ', max_prob_DWIADC)
                
                if max_prob_DCE<=0.39 or max_prob_DWIADC<=0.22:
                    
                    FTV_ROI_labels_temp[FTV_ROI_labels == i+1] = 0
                    
            
            # re-arrange the labels:
            unique_vals = np.unique(FTV_ROI_labels_temp[FTV_ROI_labels_temp > 0])
            for j, val in enumerate(unique_vals):
                FTV_ROI_labels_temp[FTV_ROI_labels_temp==val] = j+1
                       
            FTV_ROI_labels = FTV_ROI_labels_temp.astype(np.uint8)
            print('ROI merged based on probability!')
            print("Number of ROIs after merging by probability:", np.max(FTV_ROI_labels).astype(np.int16))
        # Re-calculating the number of ROIs after merging based on probability
        num_ROIs = np.max(FTV_ROI_labels)                
        if  num_ROIs==0 and args.train_or_test=='train' :           
            '''
            if this is processing training data and there are not ROIs detected, using the roi groundtruth is allowed
            '''
            FTV_ROI_labels = FTV_ROI_gt.astype(np.uint8)
                        
        '''
        Saving the FTV ROI
        '''        
        FTV_ROI_labels_sitk = sitk.GetImageFromArray(FTV_ROI_labels)
        FTV_ROI_labels_sitk.CopyInformation(FTV_ROI_seg_sitk)
        
        sitk.WriteImage(FTV_ROI_labels_sitk, os.path.join(ROI_selected_save_folder, DCE_pred_names[n]))
        
            
            
                    
                
                    
                 
    