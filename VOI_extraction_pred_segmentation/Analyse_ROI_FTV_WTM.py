import sys
import os
import numpy as np
import pandas as pd
from natsort import natsorted
import SimpleITK as sitk
from skimage.measure import label
import argparse
from openpyxl import load_workbook
from scipy.spatial.distance import cdist
from skimage.measure import regionprops
from sklearn.cluster import DBSCAN
from surface_distance import metrics
from utils import get_mask_names
from surface_distance import compute_surface_distances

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
    
    # Apply DBSCAN clustering (eps: max distance for grouping, min_samples: 1 since we already labeled components)
    distance_threshold_mm = 5.0  # Adjust as needed
    clustering = DBSCAN(eps=distance_threshold_mm, min_samples=1, metric="precomputed").fit(min_distances)
    new_ROI_labels = np.zeros(FTV_ROI_labels.shape)
    # Print cluster assignments
    for i, cluster_id in enumerate(clustering.labels_):
        new_ROI_labels[FTV_ROI_labels==i+1] = cluster_id+1
        print(f"Region {i+1} -> Cluster {cluster_id}")
        
    return new_ROI_labels

def get_dice(prediction, ground_truth):
    """
    Calculate the Dice coefficient between two 3D binary volumes.
    """
    true_volume = np.asarray(ground_truth).astype(bool)
    pred_volume = np.asarray(prediction).astype(bool)

    # Logical AND to find the intersection
    intersection = np.logical_and(true_volume, pred_volume)

    # Calculate Dice coefficient
    dice = 2. * intersection.sum() / (true_volume.sum() + pred_volume.sum())

    return dice
        
if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--train_or_test', help='if precessing train or test prediction', default='train', type=str)
    
    args = parser.parse_args()
    root = 'ROOT_PATH'
    
    if args.train_or_test=='test':
        
        test_case_spreadsheet = os.path.join(root,'segmentation_data_partition','test_cases.xlsx')
        case_names = natsorted(pd.read_excel(test_case_spreadsheet, sheet_name='test')['Cases'].tolist())
        
        FTV_ROI_gt_folder = os.path.join(root,'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task009_breastDCEFTVWTMROI', 'labelsTs')    
        FTV_ROI_pred_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task009_breastDCEFTVWTMROI')
        
        DCE_SEG_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task003_breastDCE', 'labelsTs') 
        DCE_SEG_probmap_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task003_breastDCE_probmap')
        DCE_SEG_pred_folder = os.path.join(root,  'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task003_breastDCE')
        
        DWIADC_SEG_gt_folder = os.path.join(root, 'dataset', 'nnUNet_raw_data_base', 'nnUNet_raw_data', 'Task006_breastDWIADCFTV', 'labelsTs') 
        DWIADC_SEG_probmap_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task006_breastDWIADCFTV_probmap')
        DWIADC_SEG_pred_folder = os.path.join(root, 'dataset', 'nnUNet_prediction_small_DC_and_CE_loss', 'Task006_breastDWIADCFTV')
        
        excel_name = 'Merging_data_test.xlsx'
        
    else:
      
        train_case_spreadsheet = os.path.join(root,'segmentation_data_partition','Case_partition.xlsx') 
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
    
        excel_name = 'Merging_data_train.xlsx'
    
            
    DCE_gt_names, DCE_pred_names = get_mask_names(DCE_SEG_gt_folder, DCE_SEG_probmap_folder)
    DWIADC_gt_names, DWIADC_pred_names = get_mask_names(DWIADC_SEG_gt_folder, DWIADC_SEG_probmap_folder)
    FTV_gt_names, FTV_pred_names = get_mask_names(FTV_ROI_gt_folder, FTV_ROI_pred_folder)
    assert len(case_names) == len(FTV_pred_names) == len(DCE_pred_names) == len(DWIADC_pred_names)
            
    All_cases_still_need_merging_TP = []
    All_aliases_still_need_merging_TP = []
    All_TP_max_prob_DCE = []
    All_FP_max_prob_DCE = []
    All_TP_avg_prob_DCE = []
    All_FP_avg_prob_DCE = []
    
    All_cases_still_need_merging_FP = []
    All_aliases_still_need_merging_FP = []
    All_TP_max_prob_DWIADC = []
    All_FP_max_prob_DWIADC = []
    All_TP_avg_prob_DWIADC = []
    All_FP_avg_prob_DWIADC = []
 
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
            # print(DCE_gt_names[n], 'still need to merge based on probability')
            
            DCE_SEG_probmap, _ = read_nifti_image(os.path.join(DCE_SEG_probmap_folder, DCE_pred_names[n]))    
            DCE_seg, _ = read_nifti_image(os.path.join(DCE_SEG_pred_folder, DCE_pred_names[n]))
            
            DWIADC_SEG_probmap, _ = read_nifti_image(os.path.join(DWIADC_SEG_probmap_folder, DWIADC_pred_names[n]))   
            DWIADC_seg, _ = read_nifti_image(os.path.join(DWIADC_SEG_pred_folder, DWIADC_pred_names[n]))
            for i in range(num_ROIs):
                print("Index of ROIs:", i+1)
                dice = get_dice(np.uint8(FTV_ROI_labels == i+1), FTV_ROI_gt)
                
                if dice>0:
                    print('This ROI is a TP.')
                    All_cases_still_need_merging_TP.append(case_name)
                    All_aliases_still_need_merging_TP.append(DCE_gt_names[n])
                    
                    TP_max_prob_DCE = np.max(np.uint8(FTV_ROI_labels == i+1)*DCE_SEG_probmap)
                    All_TP_max_prob_DCE.append(TP_max_prob_DCE)
                    print('Max probability in this region on DCE prediction is: ', TP_max_prob_DCE)
                    TP_max_prob_DWIADC = np.max(np.uint8(FTV_ROI_labels == i+1)*DWIADC_SEG_probmap)
                    All_TP_max_prob_DWIADC.append(TP_max_prob_DWIADC)
                    print('Max probability in this region on DWIADC prediction is: ', TP_max_prob_DWIADC)
                                        
                    TP_avg_prob_DCE = np.mean((np.uint8(FTV_ROI_labels == i+1)*DCE_SEG_probmap)[DCE_seg>0])
                    All_TP_avg_prob_DCE.append(TP_avg_prob_DCE)
                    print('Avg probability in this region on DCE prediction is: ', TP_avg_prob_DCE)
                    TP_avg_prob_DWIADC = np.mean((np.uint8(FTV_ROI_labels == i+1)*DWIADC_SEG_probmap)[DWIADC_seg>0])
                    All_TP_avg_prob_DWIADC.append(TP_avg_prob_DWIADC)
                    print('Avg probability in this region on DWIADC prediction is: ', TP_avg_prob_DWIADC)
                else: 
                    print('This ROI is a FP.')
                    All_cases_still_need_merging_FP.append(case_name)
                    All_aliases_still_need_merging_FP.append(DCE_gt_names[n])
                    
                    FP_max_prob_DCE = np.max(np.uint8(FTV_ROI_labels == i+1)*DCE_SEG_probmap)
                    All_FP_max_prob_DCE.append(FP_max_prob_DCE)
                    print('Max probability in this region on DCE prediction is: ', FP_max_prob_DCE)
                    FP_max_prob_DWIADC = np.max(np.uint8(FTV_ROI_labels == i+1)*DWIADC_SEG_probmap)
                    All_FP_max_prob_DWIADC.append(FP_max_prob_DWIADC)
                    print('Max probability in this region on DWIADC prediction is: ', FP_max_prob_DWIADC)
                    
                    FP_avg_prob_DCE = np.mean((np.uint8(FTV_ROI_labels == i+1)*DCE_SEG_probmap)[DCE_seg>0])
                    All_FP_avg_prob_DCE.append(FP_avg_prob_DCE)
                    print('Avg probability in this region on DCE prediction is: ', FP_avg_prob_DCE)
                    FP_avg_prob_DWIADC = np.mean((np.uint8(FTV_ROI_labels == i+1)*DWIADC_SEG_probmap)[DWIADC_seg>0])
                    All_FP_avg_prob_DWIADC.append(FP_avg_prob_DWIADC)
                    print('Avg probability in this region on DWIADC prediction is: ', FP_avg_prob_DWIADC)
                    
    merging_data_TP = {'Case names': All_cases_still_need_merging_TP,
                       'Case aliases': All_aliases_still_need_merging_TP,
                    'Max probability TP DCE prediction': All_TP_max_prob_DCE,
                    'Avg probability TP DCE prediction': All_TP_avg_prob_DCE, 
                    'Max probability TP DWIADC prediction': All_TP_max_prob_DWIADC,
                    'Avg probability TP DWIADC prediction': All_TP_avg_prob_DWIADC,}
    
    merging_data_FP = {'Case names': All_cases_still_need_merging_FP,
                       'Case aliases': All_aliases_still_need_merging_FP,
                    'Max probability FP DCE prediction': All_FP_max_prob_DCE,
                    'Avg probability FP DCE prediction': All_FP_avg_prob_DCE, 
                    'Max probability FP DWIADC prediction': All_FP_max_prob_DWIADC,
                    'Avg probability FP DWIADC prediction': All_FP_avg_prob_DWIADC,                        
                    }
    
        
    df_TP = pd.DataFrame(merging_data_TP)
    df_FP = pd.DataFrame(merging_data_FP)
    with pd.ExcelWriter(excel_name) as writer:
        df_TP.to_excel(writer, sheet_name="TP", index=False)
        df_FP.to_excel(writer, sheet_name="FP", index=False)
           
   