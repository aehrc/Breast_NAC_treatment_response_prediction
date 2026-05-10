import os
import sys
import os
from natsort import natsorted
from utils import Dilation
import SimpleITK as sitk
import numpy as np
import argparse

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--idx', help='Either the train or the test folder. 0:train 1:test',type=int, default=1)
    args = parser.parse_args()
    
    train_or_test = ['train', 'test']
    root_path =  'ROOT_PATH'
    data_path = os.path.join(root_path, 'save_path/dataset_for_classification_gt_seg',train_or_test[args.idx]) 
    
    case_names = natsorted(os.listdir(data_path))
    
    mask_names = ['DCE_gt', 'DWIADC_gt']
    
    for case_name in case_names:
        print('Case name:', case_name)
        case_path = os.path.join(data_path, case_name)
        
        for mask_name in mask_names:
            
            mask_path = os.path.join(case_path, mask_name+'.nii.gz')
            
            # Read the mask
            mask_image = sitk.ReadImage(mask_path)
            mask_array = sitk.GetArrayFromImage(mask_image)  # Convert to NumPy array
            
            dilated_mask_array = Dilation(mask_array, radius = 5)
            
            save_path = os.path.join(case_path, mask_name + '_Dilated.nii.gz')
        
            # Convert back to SimpleITK image
            dilated_mask_image = sitk.GetImageFromArray(dilated_mask_array.astype(np.uint8))
            
            # Copy all metadata from the original mask
            dilated_mask_image.CopyInformation(mask_image)
            
            # Save the dilated mask
            
            sitk.WriteImage(dilated_mask_image, save_path)
            
            
    print('Process completed!')
    
    

