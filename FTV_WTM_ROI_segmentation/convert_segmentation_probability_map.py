import sys
import os
import numpy as np
import SimpleITK as sitk
from natsort import natsorted
import argparse
from pathlib import Path
import pickle

def get_nii_gz_files(directory):
    """
    Get a list of .nii.gz files in the specified directory.

    Args:
        directory (str): The path to the directory.

    Returns:
        list: A list of .nii.gz file names.
    """
    return [f for f in os.listdir(directory) if f.endswith('.nii.gz')]

def extract_id(filename):
    # Create a Path object
    file_path = Path(filename)
    
    # Check and remove '.nii.gz' extension specifically
    if file_path.suffix == '.gz' and file_path.stem.endswith('.nii'):
        base = file_path.stem[:-4]  # Remove '.nii' from the stem
    else:
        base = file_path.stem

    return base

def restore_ori_size_probmap(pkl_data, npz_data):
    prob_array = np.zeros(pkl_data['original_size_of_raw_data'], dtype=np.float16)
    prob_array[pkl_data['crop_bbox'][0][0]:pkl_data['crop_bbox'][0][1], pkl_data['crop_bbox'][1][0]:pkl_data['crop_bbox'][1][1], pkl_data['crop_bbox'][2][0]:pkl_data['crop_bbox'][2][1]]=npz_data
    return prob_array

if __name__ == "__main__":

    # Create the parser
    parser = argparse.ArgumentParser(description="Process some data.")

    # Add the arguments
    parser.add_argument("-train_or_test", type=str, help="If it is training or testing", default='test')
    parser.add_argument("-result_path", type=str, help="The input file containing data", default='nnUNet_prediction_small_DC_and_CE_loss')
    parser.add_argument("-task_name", type=str, help="The name of the task", default='Task003_breastDCE')
    parser.add_argument("-plan_name", type=str, help="The output file to save results", default = 'nnUNetTrainerV2_MedNeXt_S_kernel3__nnUNetPlansv2.1_trgSp_1x1x1')
   
    # Parse arguments
    args = parser.parse_args()
   
    root = 'ROOT_PATH'
        
    
    if args.train_or_test == 'train':
        
        pred_root_path = os.path.join(root, 'MedNeXt_venv', 'dataset', args.result_path,'nnUNet','3d_fullres',
                                      args.task_name, args.plan_name)
        
        for f in range(0, 5):
    
            pred_path = os.path.join(pred_root_path, 'fold_'+str(f), 'validation_raw')
    
            pred_list = natsorted(get_nii_gz_files(pred_path))
            
            save_folder = os.path.join(os.path.dirname(pred_path), 'validation_raw_probmap')
            os.makedirs(save_folder, exist_ok=True)
            
            for name in pred_list:
                name_stem = extract_id(name)
                
                '''
                get prediction from probmaps
                '''
                prob_map_npz = np.load(os.path.join(pred_path, name_stem + '.npz'))
                
                prob_map = prob_map_npz['softmax'][1,:,:,:]
                
                # Open the .pkl file in binary read mode
                with open(os.path.join(pred_path, name_stem + '.pkl'), 'rb') as file:
                    # Load the data from the file
                    pkl_data = pickle.load(file)
                    
                if not np.array_equal(np.array(prob_map.shape),pkl_data['original_size_of_raw_data']):
                    print('prob map is not the same size as the original image!')
                    prediction = restore_ori_size_probmap(pkl_data, prob_map)
                else: 
                    prediction = prob_map
                    
                seg_binary = sitk.ReadImage(os.path.join(pred_path, name_stem))
                
                prediction = prediction.astype(np.float32)
                
                prediction_sitk = sitk.GetImageFromArray(prediction) 
                
                prediction_sitk.SetOrigin(seg_binary.GetOrigin())       # Set the origin
                prediction_sitk.SetSpacing(seg_binary.GetSpacing())     # Set the voxel spacing
                prediction_sitk.SetDirection(seg_binary.GetDirection()) # Set the direction cosine matrix
                
                sitk.WriteImage(prediction_sitk, os.path.join(save_folder, name))
                    
    elif args.train_or_test == 'test':
        pred_root_path = os.path.join(root, 'MedNeXt_venv', 'dataset', args.result_path, args.task_name)
        
        pred_path = pred_root_path
        
        pred_list = natsorted(get_nii_gz_files(pred_path))
        
        save_folder = os.path.join(os.path.dirname(pred_path), args.task_name + '_probmap')
        
        os.makedirs(save_folder, exist_ok=True)

        for name in pred_list:
            name_stem = extract_id(name)
            
            '''
            get prediction from probmaps
            '''
            prob_map_npz = np.load(os.path.join(pred_path, name_stem + '.npz'))
            
            prob_map = prob_map_npz['softmax'][1,:,:,:]
            
            # Open the .pkl file in binary read mode
            with open(os.path.join(pred_path, name_stem + '.pkl'), 'rb') as file:
                # Load the data from the file
                pkl_data = pickle.load(file)
                
            if not np.array_equal(np.array(prob_map.shape),pkl_data['original_size_of_raw_data']):
                print('prob map is not the same size as the original image!')
                prediction = restore_ori_size_probmap(pkl_data, prob_map)
            else: 
                prediction = prob_map
                
            seg_binary = sitk.ReadImage(os.path.join(pred_path, name_stem))
            
            prediction = prediction.astype(np.float32)
            
            prediction_sitk = sitk.GetImageFromArray(prediction) 
            
            prediction_sitk.SetOrigin(seg_binary.GetOrigin())       # Set the origin
            prediction_sitk.SetSpacing(seg_binary.GetSpacing())     # Set the voxel spacing
            prediction_sitk.SetDirection(seg_binary.GetDirection()) # Set the direction cosine matrix
            
            sitk.WriteImage(prediction_sitk, os.path.join(save_folder, name))
            
    elif args.train_or_test == 'train_sweep':
        
        pred_root_path = os.path.join(root, 'MedNeXt_venv', 'dataset', args.result_path,'nnUNet','3d_fullres',
                                      args.task_name, args.plan_name, 'cv_niftis_raw_all')
        
        pred_path = pred_root_path
        
        pred_list = natsorted(get_nii_gz_files(pred_path))
        
        save_folder = os.path.join(os.path.dirname(pred_path), 'val_sweep_probmap')
        
        os.makedirs(save_folder, exist_ok=True)

        for name in pred_list:
            name_stem = extract_id(name)
            
            '''
            get prediction from probmaps
            '''
            prob_map_npz = np.load(os.path.join(pred_path, name_stem + '.npz'))
            
            prob_map = prob_map_npz['softmax'][1,:,:,:]
            
            # Open the .pkl file in binary read mode
            with open(os.path.join(pred_path, name_stem + '.pkl'), 'rb') as file:
                # Load the data from the file
                pkl_data = pickle.load(file)
                
            if not np.array_equal(np.array(prob_map.shape),pkl_data['original_size_of_raw_data']):
                print('prob map is not the same size as the original image!')
                prediction = restore_ori_size_probmap(pkl_data, prob_map)
            else: 
                prediction = prob_map
                
            seg_binary = sitk.ReadImage(os.path.join(pred_path, name_stem))
            
            prediction = prediction.astype(np.float32)
            
            prediction_sitk = sitk.GetImageFromArray(prediction) 
            
            prediction_sitk.SetOrigin(seg_binary.GetOrigin())       # Set the origin
            prediction_sitk.SetSpacing(seg_binary.GetSpacing())     # Set the voxel spacing
            prediction_sitk.SetDirection(seg_binary.GetDirection()) # Set the direction cosine matrix
            
            sitk.WriteImage(prediction_sitk, os.path.join(save_folder, name))

            
            
        