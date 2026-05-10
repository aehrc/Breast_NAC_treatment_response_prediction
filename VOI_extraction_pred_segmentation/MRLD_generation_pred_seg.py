import os
import numpy as np
from natsort import natsorted
import argparse
from skimage.measure import label
import SimpleITK as sitk
import json
from utils import (read_nifti_image, process_sitk_segmentation, compute_tumor_volume, 
                   compute_equivalent_diameter_from_volume, group_ROIs_base_on_boundary_distance,
                   downsample_sitk_image)


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()    
    parser.add_argument('--train_or_test', help='if processing training or testing set', default='train', type=str)
    parser.add_argument('--json_file_name', help='the name of the json file saving the calculated MRLD', default='All_size_info_', type=str)
    
    args = parser.parse_args()
    
    root_path = 'ROOT_PATH'
    data_path = os.path.join(root_path, 'dataset_for_classification_pred_seg', args.train_or_test)    
            
    case_names = natsorted([f for f in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, f))])
        
    All_size_info = {}
   
    for i, case_name in enumerate(case_names):
        print(case_name)
        case_path = os.path.join(data_path, case_name)
        
        # Get Sorted Folder Names (Only Directories)
        folder_names = natsorted([f for f in os.listdir(case_path) if os.path.isdir(os.path.join(case_path, f))])
    
        case_MRLD = {}
    
        for folder_name in folder_names:
            TP_ROI_path = os.path.join(case_path, folder_name, 'DWIADC_seg.nii.gz')
            
            # Ensure File Exists
            if not os.path.exists(TP_ROI_path):
                print(f"Warning: {TP_ROI_path} not found. Skipping.")
                continue
    
            seg_arrary, seg_sitk = read_nifti_image(TP_ROI_path)
            spacing = np.array(seg_sitk.GetSpacing())[::-1] 
            
            labeled_seg = label(seg_arrary, connectivity=3)
            
            if np.max(labeled_seg)>0:
                labeled_seg_arrary = group_ROIs_base_on_boundary_distance(labeled_seg, spacing)
        
                try:
                    MRLD = process_sitk_segmentation(labeled_seg_arrary, spacing)
                except MemoryError:
                    print(f"MemoryError encountered! Downsampling {TP_ROI_path} by 0.5 and retrying.")
                    seg_sitk = downsample_sitk_image(seg_sitk, scale_factor=0.5)
                    seg_arrary = sitk.GetArrayFromImage(seg_sitk)
                    
                    spacing = np.array(seg_sitk.GetSpacing())[::-1] 
                    
                    labeled_seg = label(seg_arrary, connectivity=3)
                    labeled_seg_arrary = group_ROIs_base_on_boundary_distance(labeled_seg, spacing)
                    
                    MRLD = process_sitk_segmentation(labeled_seg_arrary, spacing)
                    
                                
                print('MRLD is:', MRLD)
        
                tumor_volume_mm3 = compute_tumor_volume(labeled_seg_arrary, spacing)
                D_cm = compute_equivalent_diameter_from_volume(tumor_volume_mm3)
        
                case_MRLD[f"{folder_name} MRLD"] = MRLD
                case_MRLD[f"{folder_name} equivalent diameter"] = D_cm
                
        
                # Clean up Memory
                del seg_arrary, seg_sitk, labeled_seg, labeled_seg_arrary
                
            else:
                
                case_MRLD[f"{folder_name} MRLD"] = None
                case_MRLD[f"{folder_name} equivalent diameter"] = None
    
        # Corrected Dictionary Assignment
        All_size_info[case_name] = case_MRLD
    
    with open(args.json_file_name + args.train_or_test + '.json', "w") as f:
        json.dump(All_size_info, f, indent=4)  # Save everything as a single JSON dictionary

    print(f"Saved All_size_info to {args.json_file_name + args.train_or_test + '.json'}")