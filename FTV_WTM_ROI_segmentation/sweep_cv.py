import os
import sys
import shutil
import time
import argparse
if __name__ == '__main__':
    start = time.time() 
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--cv_folder', help='the folder of where the out of fold cross validation nifti and pkl files are', type=str, default="Task003_breastDCE/nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1")
    
    args = parser.parse_args()  
    
    cv_path = 'dataset_path/dataset/nnUNet_results_small_DC_and_CE_loss/nnUNet/3d_fullres'
    cv_path = os.path.join(cv_path, args.cv_folder)
    # fold_num = [0,1,2,3,4]
    # os.makedirs(os.path.join(cv_path, 'val_sweep'), exist_ok=True)
    os.makedirs(os.path.join(cv_path, 'cv_niftis_raw_all'), exist_ok=True)
    
    for i in range(0,5):
        fold_path = os.path.join(cv_path, 'fold_' + str(i), 'validation_raw')
        items = os.listdir(fold_path)
        for item in items:
            if item.find('breast')!=-1 and ((item.find('.nii.gz')!=-1 or item.find('.pkl')!=-1) or (item.find('.nii.gz')!=-1 or item.find('.npz')!=-1)):
                # sweep this into a val_sweep folder
                # shutil.copy2(os.path.join(fold_path, item), os.path.join(cv_path, 'val_sweep', item))
                shutil.copy2(os.path.join(fold_path, item), os.path.join(cv_path, 'cv_niftis_raw_all', item))
            
            
    # Record the end time
    end = time.time()
    
    # Calculate the elapsed time (in seconds)
    elapsed_time = end - start
    
    # Print or return the elapsed time
    print(f"Elapsed time: {elapsed_time} seconds")