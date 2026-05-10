import os
from natsort import natsorted
from skimage.transform import resize
import numpy as np
import SimpleITK as sitk
from data.augmenter_monai import AugmentationMonaiGPU
from skimage.morphology import ball
from scipy.ndimage import binary_dilation
import json
import openpyxl
from openpyxl import load_workbook
import re

def sort_roi_folders(roi_folders):
    """
    Sort ROI folders so that:
    TP comes first,
    then FP folders in numeric order: FP1, FP2, FP10
    """

    def sort_key(name):
        if name == "TP":
            return (0, 0)

        match = re.match(r"^FP(\d+)$", name)
        if match:
            return (1, int(match.group(1)))

        return (2, name)

    return sorted(roi_folders, key=sort_key)

def Normalize_zero_mean_unit_variance(image):
    norm_image = (image - image.mean())/image.std()
    return norm_image

def Normalize_zero_one(image):
    norm_image = (image - np.min(image))/(np.max(image)-np.min(image))
    norm_image[norm_image>1]=1
    norm_image[norm_image<0]=0
    return norm_image

def Normalize_customize (img, given_mean, given_std):
    
#    normalize the image into a given mean and std
 
    norm_img = Normalize_zero_mean_unit_variance(img)
    norm_img = (norm_img + given_mean)* given_std
 
    return norm_img

def unique(list1): 
      
    # insert the list to the set 
    list_set = set(list1) 
    # convert the set to the list 
    unique_list = (list(list_set)) 
    return unique_list
    
def strfind(s, ch):
    return [i for i, ltr in enumerate(s) if ltr == ch]

def Dilation(mask, radius = 5):
    # Create a ball-shaped structuring element with a radius of 5
    structuring_element = ball(radius)
    
    # Apply binary dilation to expand the mask by 5 pixels
    expanded_mask = binary_dilation(mask, structure=structuring_element)
    
    return expanded_mask.astype(int)

def make_folder(folder_path):
    if not os.path.exists(folder_path):        
        os.makedirs(folder_path, exist_ok=True)
      

def import_image_sequences(folder_path, case_name, seq_names):    
   
    sequence_data = []
    for j, seq_name in enumerate(seq_names):
        image_path = os.path.join(folder_path, seq_name + '.nii.gz')
        img_sitk = sitk.ReadImage(image_path)
        
        img = np.transpose(sitk.GetArrayFromImage(img_sitk), (1, 2, 0)) 
        img = img.astype(np.float32)
    
        sequence_data.append(img)
              
    return sequence_data


def normalize_DCE_new(DCE_data, if_maskout=False, if_dilation_mask = False):
   
    if not if_dilation_mask:
    
        DCE_to_normalize = DCE_data[:-1]
        DCE_seg = DCE_data[-1]    
        DCE_0000 = DCE_data[0]
        # Calculate the mean of baseline within the segmented region
        baseline_mean = DCE_0000[DCE_seg>0].mean()
        
        if if_maskout:        
            dilated_DCE_seg = Dilation(DCE_seg, radius = 5)
            # Set voxels outside the segmentation region to zero
            norm_DCE_data = [np.where(dilated_DCE_seg == 0, 0, img) for img in DCE_to_normalize]
            norm_DCE_data = [img / baseline_mean for img in norm_DCE_data]
            print('mask out images')
        else:
            # Normalize each DCE image by the baseline mean
            norm_DCE_data = [img / baseline_mean for img in DCE_to_normalize]
            
        norm_DCE_data.append(DCE_seg)
            
    else:
        
        DCE_to_normalize = DCE_data[:-2]
        DCE_seg = DCE_data[-2] 
        dilated_DCE_seg = DCE_data[-1] 
        DCE_0000 = DCE_data[0]
        # Calculate the mean of baseline within the segmented region
        baseline_mean = DCE_0000[DCE_seg>0].mean()
        # Set voxels outside the segmentation region to zero
        norm_DCE_data = [np.where(dilated_DCE_seg == 0, 0, img) for img in DCE_to_normalize]
        norm_DCE_data = [img / baseline_mean for img in norm_DCE_data]
        
        norm_DCE_data = norm_DCE_data + [DCE_seg] + [dilated_DCE_seg]
       
    return norm_DCE_data


def normalize_DWIADC_new(DWIADC_data, if_maskout=False, if_dilation_mask = False):
    
    if not if_dilation_mask:
        
        DWI_to_normalize = DWIADC_data[:-2]
        DWIADC_seg = DWIADC_data[-1]
        
        DWIADC_0000 = DWIADC_data[0]
        baseline_mean = DWIADC_0000[DWIADC_seg>0].mean()
        
        ADC_image = DWIADC_data[-2]
        
        if if_maskout:
            # Set voxels outside the segmentation region to zero
            dilated_DWIADC_seg = Dilation(DWIADC_seg, radius = 5)
            # Set voxels outside the segmentation region to zero
            norm_DWI_data = [np.where(dilated_DWIADC_seg == 0, 0, img) for img in DWI_to_normalize]
            norm_DWI_data = [img / baseline_mean for img in norm_DWI_data]
            
            ADC_image_mask_out = np.where(dilated_DWIADC_seg == 0, 0, ADC_image)
            
            norm_DWIADC_data = norm_DWI_data + [ADC_image_mask_out] + [DWIADC_seg]
            # print('mask out images')
        else:
            
            norm_DWI_data = [img / baseline_mean for img in DWI_to_normalize]
            norm_DWIADC_data = norm_DWI_data + [ADC_image] + [DWIADC_seg]
            
    else:
        
        DWI_to_normalize = DWIADC_data[:-3]
        DWIADC_seg = DWIADC_data[-2]
        dilated_DWIADC_seg =  DWIADC_data[-1]
        
        DWIADC_0000 = DWIADC_data[0]
        baseline_mean = DWIADC_0000[DWIADC_seg>0].mean()
        
        ADC_image = DWIADC_data[-3]
        
        # Set voxels outside the segmentation region to zero
        norm_DWI_data = [np.where(dilated_DWIADC_seg == 0, 0, img) for img in DWI_to_normalize]
        norm_DWI_data = [img / baseline_mean for img in norm_DWI_data]
        
        ADC_image_mask_out = np.where(dilated_DWIADC_seg == 0, 0, ADC_image)
        
        norm_DWIADC_data = norm_DWI_data + [ADC_image_mask_out] + [DWIADC_seg] + [dilated_DWIADC_seg]
    
    return norm_DWIADC_data

def is_folder_not_empty(folder_path):
    return bool(os.listdir(folder_path))

def one_hot_label (labels):
    # Number of classes (3 in this case: 0, 1, and 2)
    num_classes = 3
    
    # Convert labels to one-hot encoding
    one_hot_labels = np.eye(num_classes)[labels]
    
    return one_hot_labels


def split_dataframe_into_chunks(train_meta_df, chunk_size=8):
    # Number of chunks to split the dataframe into
    num_chunks = len(train_meta_df) // chunk_size + (1 if len(train_meta_df) % chunk_size != 0 else 0)
    
    # Use numpy's array_split to split the dataframe into chunks
    chunks = np.array_split(train_meta_df, num_chunks)
    
    # Reset index for each chunk
    for i in range(len(chunks)):
        chunks[i] = chunks[i].reset_index(drop=True)
    
    return chunks
             
def import_all_image_sequences_using_gt_seg_dilation_seg(folder_path, meta_df, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_gt', 'DCE_gt_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_gt', 'DWIADC_gt_Dilated']
    
    all_case_names = []
    for i, case_name in enumerate(case_names):
       
        # print(case_name)
        img_data_per_case = []   
        lab_data_per_case = []
        
        case_folder = os.path.join(folder_path, 'breast_' + case_name)
        
        temp_data = []
        
        if os.path.exists(case_folder):
            if is_folder_not_empty(case_folder):
                # print(breast_folder)
                # if the breast ROI folder is not empty
                all_case_names.append(case_name)
              
                if len(sequences['DCE'])>0: # there are DCE sequences               
                    # read all DCE sequences and then select
                    DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)
                    
                    img_data_per_case.extend(DCE_data)  
                    
                    temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))
                
                if len(sequences['DWIADC'])>0:# there are DWIADC sequences    
                    # read all DCEADC sequences and then select
                    DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)
                    
                    img_data_per_case.extend(DWIADC_data)
                    
                    temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                    
                temp_data_array = np.array(temp_data)
                                                  
                img_data.append(temp_data_array)
                    
                '''                    
                set label: if pcr positive assign 1
                           if pcr negative assign 0                          
                '''
                    
                if meta_df['pcr'][i] == 0:
                    # pcr negative breast
                    lab_data_per_case = 0
    
                elif meta_df['pcr'][i] == 1:
                    # pcr postive breast
                    lab_data_per_case = 1
                    
                else:
                    
                    raise ValueError('Label assignment failed!')
                    
                lab_data.append(lab_data_per_case)
                
                '''
                Perform augmentation
                '''
            
                if if_aug > 0:
                   
                    # if_aug has to be 3 or 5
                    random_states = np.random.randint(0, 100, size=if_aug-1)# generate aug num -1 (flip does not need a random state)
                   
                    # print('random_states: ', random_states)
                    AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                    
                    if if_balance:
                        if lab_data_per_case == 0:
                            slc = [np.random.randint(0, if_aug)] 
                        else:
                            aug_index = np.arange(0, if_aug, 1)
                            slc = aug_index.tolist()
                    else:
                        aug_index = np.arange(0, if_aug, 1)
                        slc = aug_index.tolist()
                                        
                    aug_items = AUG.select_aug(slc)
        
                    # normalize the augmented images
                    for ii, aug_item in enumerate(aug_items):
                        all_case_names.append(case_name)
                        img_data.append(np.array(aug_item))   
                        lab_data.append(lab_data_per_case)                        
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, all_case_names

def import_all_image_sequences_using_pred_seg_dilation_seg(folder_path, meta_df, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_seg', 'DCE_seg_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_seg', 'DWIADC_seg_Dilated']
        
    all_case_names = []
    for i, case_name in enumerate(case_names):
        
        # print(case_name)
        img_data_per_case = []   
        lab_data_per_case = []
        
        case_folder = os.path.join(folder_path, 'breast_' + case_name, 'TP')
        
        temp_data = []
        
        if os.path.exists(case_folder):
            if is_folder_not_empty(case_folder):
                # print(breast_folder)
                # if the breast ROI folder is not empty
                all_case_names.append(case_name)
                            
                if len(sequences['DCE'])>0: # there are DCE sequences
                    # read all DCE sequences and then select
                    DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)
                    
                    img_data_per_case.extend(DCE_data)  
                    
                    temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))
                
                if len(sequences['DWIADC'])>0:# there are DWIADC sequences    
                    # read all DWIADC sequences and then select
                    DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)
                    
                    img_data_per_case.extend(DWIADC_data)
                    
                    temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                    
                temp_data_array = np.array(temp_data)
                                                  
                img_data.append(temp_data_array)
                    
                '''                    
                set label: if pcr positive assign 1
                           if pcr negative assign 0                          
                '''
                    
                if meta_df['pcr'][i] == 0:
                    # pcr negative breast
                    lab_data_per_case = 0
    
                elif meta_df['pcr'][i] == 1:
                    # pcr postive breast
                    lab_data_per_case = 1
                    
                else:
                    
                    raise ValueError('Label assignment failed!')
                    
                lab_data.append(lab_data_per_case)
                
                '''
                Perform augmentation
                '''
            
                if if_aug > 0:
                   
                    # if_aug has to be 3 or 5
                    random_states = np.random.randint(0, 100, size=if_aug-1)
                   
                    # print('random_states: ', random_states)
                    AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                    
                    if if_balance:
                        if lab_data_per_case == 0:
                            slc = [np.random.randint(0, if_aug)] 
                        else:
                            aug_index = np.arange(0, if_aug, 1)
                            slc = aug_index.tolist()
                    else:
                        aug_index = np.arange(0, if_aug, 1)
                        slc = aug_index.tolist()
                                        
                    aug_items = AUG.select_aug(slc)
        
                    # normalize the augmented images
                    for ii, aug_item in enumerate(aug_items):
                        all_case_names.append(case_name)
                        img_data.append(np.array(aug_item))   
                        lab_data.append(lab_data_per_case)                        
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, all_case_names

def import_all_image_sequences_using_pred_seg_dilation_seg_test(folder_path, meta_df, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_seg', 'DCE_seg_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_seg', 'DWIADC_seg_Dilated']
        
    all_case_names = []
    for i, case_name in enumerate(case_names):

        breast_folder = os.path.join(folder_path, 'breast_' + case_name)
        if not os.path.exists(breast_folder):
            continue

        # find all valid ROI folders for this breast
        roi_folders = []
        for folder_name in os.listdir(breast_folder):
            folder_path_this = os.path.join(breast_folder, folder_name)

            if not os.path.isdir(folder_path_this):
                continue

            if folder_name == 'TP':
                roi_folders.append(folder_name)
            elif re.match(r'^FP\d+$', folder_name):
                roi_folders.append(folder_name)

        #  sort as TP, FP1, FP2, FP3...
        roi_folders = sort_roi_folders(roi_folders)

        for roi_folder in roi_folders:
        
            case_folder = os.path.join(folder_path, 'breast_' + case_name, roi_folder)
            
            temp_data = []

            lab_data_per_ROI = None
            
            if os.path.exists(case_folder):
                if is_folder_not_empty(case_folder):
                    # print(breast_folder)
                    # if the breast ROI folder is not empty
                    all_case_names.append(case_name + '__' + roi_folder)
                                 
                    if len(sequences['DCE'])>0: # there are DCE sequences
                        # read all DCE sequences and then select
                        DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)
                        
                        # img_data_per_case.extend(DCE_data)  
                        
                        temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))
                    
                    if len(sequences['DWIADC'])>0:# there are DWIADC sequences    
                        # read all DWIADC sequences and then select
                        DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)
                        
                        temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                        
                    temp_data_array = np.array(temp_data)
                                                    
                    img_data.append(temp_data_array)
                        
                    '''                    
                    set label: if pcr positive assign 1
                            if pcr negative assign 0                          
                    '''
                        
                    if meta_df['pcr'][i] == 0:
                        # pcr negative breast
                        lab_data_per_ROI = 0
        
                    elif meta_df['pcr'][i] == 1:
                        # pcr postive breast
                        lab_data_per_ROI = 1
                        
                    else:
                        
                        raise ValueError('Label assignment failed!')
                        
                    lab_data.append(lab_data_per_ROI)
                    
                    '''
                    Perform augmentation
                    '''
                
                    if if_aug > 0:
                      
                        # if_aug has to be 3 or 5
                        random_states = np.random.randint(0, 100, size=if_aug-1)# generate aug num -1 (flip does not need a random state)
                    
                        # print('random_states: ', random_states)
                        AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                        
                        if if_balance:
                            if lab_data_per_ROI == 0:
                                slc = [np.random.randint(0, if_aug)] 
                            else:
                                aug_index = np.arange(0, if_aug, 1)
                                slc = aug_index.tolist()
                        else:
                            aug_index = np.arange(0, if_aug, 1)
                            slc = aug_index.tolist()
                                            
                        aug_items = AUG.select_aug(slc)
            
                        # normalize the augmented images
                        for ii, aug_item in enumerate(aug_items):
                            all_case_names.append(case_name)
                            img_data.append(np.array(aug_item))   
                            lab_data.append(lab_data_per_ROI)                        
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, all_case_names

def import_all_image_sequences_using_gt_seg_dilation_seg_meta_data(folder_path, meta_df, metadata_to_extract, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    meta_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_gt', 'DCE_gt_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_gt', 'DWIADC_gt_Dilated']
    
    all_case_names = []
    for i, case_name in enumerate(case_names):
       
        # print(case_name)
        img_data_per_case = []   
        lab_data_per_case = []
        meta_data_per_case = []
        case_folder = os.path.join(folder_path, 'breast_' + case_name)
        
        temp_data = []
        
        if os.path.exists(case_folder):
            if is_folder_not_empty(case_folder):
                # print(breast_folder)
                # if the breast ROI folder is not empty
                
                full_meta_data = meta_df.loc[i]
                metadata = {key: full_meta_data[key] for key in metadata_to_extract}
                
                if metadata.get('SBRgrade') == 3:
                    # this means SBRgrade is unknow for this case
                    continue
                else:
                    all_case_names.append(case_name)
                    if len(sequences['DCE'])>0: # there are DCE sequences                                    
                        # read all DCE sequences and then select
                        DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)
                        
                        img_data_per_case.extend(DCE_data)  
                        
                        temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))                        
                    
                    if len(sequences['DWIADC'])>0:# there are DWIADC sequences
                        # read all DCEADC sequences and then select
                        DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)
                        
                        img_data_per_case.extend(DWIADC_data)
                        
                        temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                        
                    temp_data_array = np.array(temp_data)
                                                      
                    img_data.append(temp_data_array)
                        
                    '''                    
                    set label: if pcr positive assign 1
                               if pcr negative assign 0                          
                    '''
                        
                    if meta_df['pcr'][i] == 0:
                        # pcr negative breast
                        lab_data_per_case = 0
        
                    elif meta_df['pcr'][i] == 1:
                        # pcr postive breast
                        lab_data_per_case = 1
                        
                    else:
                        
                        raise ValueError('Label assignment failed!')
                        
                    lab_data.append(lab_data_per_case)
                    
                    # load and normalize the meta data
                    
                    for k, key in enumerate(metadata_to_extract):
                        if key == 'age':
                            meta_data_per_case.append(np.float32(metadata.get(key)/100))#normalize age with 100
                        if key == 'Ltype':
                            one_hot_ltype = [0, 0, 0, 0]
                            one_hot_ltype[metadata.get(key)]=1
                            meta_data_per_case += list(np.float32(one_hot_ltype))
                        if key == 'hrher4g':
                            one_hot_hrher4g = [0, 0, 0, 0]
                            one_hot_hrher4g[metadata.get(key)]=1
                            meta_data_per_case += list(np.float32(one_hot_hrher4g))
                        if key == 'SBRgrade':
                            meta_data_per_case.append(np.float32(metadata.get(key)))
                        if key == 'MRLD':
                            meta_data_per_case.append(np.float32(metadata.get(key)/15))# normalized with the largest diameter in the training set
                                                   
                    meta_data.append(np.array(meta_data_per_case))
                    '''
                    Perform augmentation
                    '''
                
                    if if_aug > 0:
                       
                        # if_aug has to be 3 or 5
                        random_states = np.random.randint(0, 100, size=if_aug-1)# generate aug num -1 (flip does not need a random state)
                       
                        # print('random_states: ', random_states)
                        AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                        
                        if if_balance:
                            if lab_data_per_case == 0:
                                slc = [np.random.randint(0, if_aug)] 
                            else:
                                aug_index = np.arange(0, if_aug, 1)
                                slc = aug_index.tolist()
                        else:
                            aug_index = np.arange(0, if_aug, 1)
                            slc = aug_index.tolist()
                                            
                        aug_items = AUG.select_aug(slc)
            
                        # normalize the augmented images
                        for ii, aug_item in enumerate(aug_items):
                            all_case_names.append(case_name)
                            img_data.append(np.array(aug_item))   
                            lab_data.append(lab_data_per_case) 
                            
                            meta_data.append(np.array(meta_data_per_case))
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, meta_data, all_case_names

def import_all_image_sequences_using_pred_seg_dilation_seg_meta_data(folder_path, meta_df, metadata_to_extract, size_info_path, training_size_info_path, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    meta_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_seg', 'DCE_seg_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_seg', 'DWIADC_seg_Dilated']
    
    with open(size_info_path, "r") as file:
        size_metadata = json.load(file)
    # if this is trianing process, these two size metat data are the same.
    with open(training_size_info_path, "r") as file:
        training_size_metadata = json.load(file)
    
    max_MRLD = max(entry["TP MRLD"] for entry in training_size_metadata.values())
    
    all_case_names = []
    for i, case_name in enumerate(case_names):
       
        # print(case_name)
        img_data_per_case = []   
        lab_data_per_case = []
        meta_data_per_case = []
        case_folder = os.path.join(folder_path, 'breast_' + case_name, 'TP')
        
        temp_data = []
        
        if os.path.exists(case_folder):
            if is_folder_not_empty(case_folder):
                # print(breast_folder)
                # if the breast ROI folder is not empty
                
                full_meta_data = meta_df.loc[i]
                metadata = {key: full_meta_data[key] for key in metadata_to_extract}
                
                if metadata.get('SBRgrade') == 3:
                    # this means SBRgrade is unknow for this case
                    continue
                else:
                    all_case_names.append(case_name)                    
                    if len(sequences['DCE'])>0: # there are DCE sequences
                        # read all DCE sequences and then select
                        DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)
                        
                        img_data_per_case.extend(DCE_data)  
                        
                        temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))
                        
                    if len(sequences['DWIADC'])>0:# there are DWIADC sequences
                        # read all DCEADC sequences and then select
                        DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)
                        
                        img_data_per_case.extend(DWIADC_data)
                        
                        temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                        
                    temp_data_array = np.array(temp_data)
                                                      
                    img_data.append(temp_data_array)
                        
                    '''                    
                    set label: if pcr positive assign 1
                               if pcr negative assign 0                          
                    '''
                        
                    if meta_df['pcr'][i] == 0:
                        # pcr negative breast
                        lab_data_per_case = 0
        
                    elif meta_df['pcr'][i] == 1:
                        # pcr postive breast
                        lab_data_per_case = 1
                        
                    else:
                        
                        raise ValueError('Label assignment failed!')
                        
                    lab_data.append(lab_data_per_case)
                    
                    # load and normalize the meta data
                    
                    for k, key in enumerate(metadata_to_extract):
                        if key == 'age':
                            meta_data_per_case.append(np.float32(metadata.get(key)/100))#normalize age with 100
                        if key == 'Ltype':
                            one_hot_ltype = [0, 0, 0, 0]
                            one_hot_ltype[metadata.get(key)]=1
                            meta_data_per_case += list(np.float32(one_hot_ltype))
                        if key == 'hrher4g':
                            one_hot_hrher4g = [0, 0, 0, 0]
                            one_hot_hrher4g[metadata.get(key)]=1
                            meta_data_per_case += list(np.float32(one_hot_hrher4g))
                        if key == 'SBRgrade':
                            meta_data_per_case.append(np.float32(metadata.get(key)))
                        if key == 'MRLD':
                            meta_data_per_case.append(np.float32(size_metadata['breast_' + case_name]['TP MRLD']/max_MRLD))# normalized with the largest diameter in the training set
                            
                            
                    meta_data.append(np.array(meta_data_per_case))
                    '''
                    Perform augmentation
                    '''
                
                    if if_aug > 0:
                       
                        # if_aug has to be 3 or 5
                        random_states = np.random.randint(0, 100, size=if_aug-1)# generate aug num -1 (flip does not need a random state)
                       
                        # print('random_states: ', random_states)
                        AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                        
                        if if_balance:
                            if lab_data_per_case == 0:
                                slc = [np.random.randint(0, if_aug)] 
                            else:
                                aug_index = np.arange(0, if_aug, 1)
                                slc = aug_index.tolist()
                        else:
                            aug_index = np.arange(0, if_aug, 1)
                            slc = aug_index.tolist()
                                            
                        aug_items = AUG.select_aug(slc)
            
                        # normalize the augmented images
                        for ii, aug_item in enumerate(aug_items):
                            all_case_names.append(case_name)
                            img_data.append(np.array(aug_item))   
                            lab_data.append(lab_data_per_case) 
                            
                            meta_data.append(np.array(meta_data_per_case))
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, meta_data, all_case_names

def import_all_image_sequences_using_pred_seg_dilation_seg_meta_data_test(folder_path, meta_df, metadata_to_extract, size_info_path, training_size_info_path, sequences, device, 
                                                         if_aug=0, if_maskout = False, if_balance = False):

    img_data=[]
    lab_data = []
    meta_data = []
    case_names = meta_df['Formatted Index'].tolist()
    case_names = [f"{num:03d}" for num in case_names]
        
    all_DCE_sequences = ['DCE_0000', 'DCE_0001', 'DCE_0002', 'DCE_seg', 'DCE_seg_Dilated']
    all_DWI_sequences = ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004', 'DWIADC_seg', 'DWIADC_seg_Dilated']
    
    with open(size_info_path, "r") as file:
        size_metadata = json.load(file)
    # if this is trianing process, these two size metat data are the same.
    with open(training_size_info_path, "r") as file:
        training_size_metadata = json.load(file)
    
    max_MRLD = max(entry["TP MRLD"] for entry in training_size_metadata.values())
    
    all_case_names = []
   
    for i, case_name in enumerate(case_names):

        breast_folder = os.path.join(folder_path, 'breast_' + case_name)
        if not os.path.exists(breast_folder):
            continue

        # find all valid ROI folders for this breast
        roi_folders = []
        for folder_name in os.listdir(breast_folder):
            folder_path_this = os.path.join(breast_folder, folder_name)

            if not os.path.isdir(folder_path_this):
                continue

            if folder_name == 'TP':
                roi_folders.append(folder_name)
            elif re.match(r'^FP\d+$', folder_name):
                roi_folders.append(folder_name)

        # sort as TP, FP1, FP2, FP3...
        roi_folders = sort_roi_folders(roi_folders)

        for roi_folder in roi_folders:

            case_folder = os.path.join(folder_path, 'breast_' + case_name, roi_folder)
            
            temp_data = []

            lab_data_per_ROI = None
            meta_data_per_ROI = []
            
            if os.path.exists(case_folder):
                if is_folder_not_empty(case_folder) and size_metadata['breast_' + case_name][roi_folder + ' MRLD'] is not None:
                    # print(breast_folder)
                    # if the breast ROI folder is not empty
                    
                    full_meta_data = meta_df.loc[i]
                    metadata = {key: full_meta_data[key] for key in metadata_to_extract}
                    
                    if metadata.get('SBRgrade') == 3:
                        # this means SBRgrade is unknow for this case
                        continue
                    else:
                        all_case_names.append(case_name+'__'+roi_folder)                    
                        if len(sequences['DCE'])>0: # there are DCE sequences
                            # read all DCE sequences and then select
                            DCE_data = import_image_sequences(case_folder, case_name, all_DCE_sequences)                                                 
                            
                            temp_data.extend(normalize_DCE_new(DCE_data, if_maskout, if_dilation_mask = True))
                            
                        if len(sequences['DWIADC'])>0:# there are DWIADC sequences
                            # read all DCEADC sequences and then select
                            DWIADC_data = import_image_sequences(case_folder, case_name, all_DWI_sequences)                                                        
                            
                            temp_data.extend(normalize_DWIADC_new(DWIADC_data, if_maskout, if_dilation_mask = True))
                            
                        temp_data_array = np.array(temp_data)
                                                        
                        img_data.append(temp_data_array)
                            
                        '''                    
                        set label: if pcr positive assign 1
                                if pcr negative assign 0                          
                        '''
                            
                        if meta_df['pcr'][i] == 0:
                            # pcr negative breast
                            lab_data_per_ROI = 0
            
                        elif meta_df['pcr'][i] == 1:
                            # pcr postive breast
                            lab_data_per_ROI = 1
                            
                        else:
                            
                            raise ValueError('Label assignment failed!')
                            
                        lab_data.append(lab_data_per_ROI)
                        
                        # load and normalize the meta data
                        
                        for k, key in enumerate(metadata_to_extract):
                            if key == 'age':
                                meta_data_per_ROI.append(np.float32(metadata.get(key)/100))#normalize age with 100
                            if key == 'Ltype':
                                one_hot_ltype = [0, 0, 0, 0]
                                one_hot_ltype[metadata.get(key)]=1
                                meta_data_per_ROI += list(np.float32(one_hot_ltype))
                            if key == 'hrher4g':
                                one_hot_hrher4g = [0, 0, 0, 0]
                                one_hot_hrher4g[metadata.get(key)]=1
                                meta_data_per_ROI += list(np.float32(one_hot_hrher4g))
                            if key == 'SBRgrade':
                                meta_data_per_ROI.append(np.float32(metadata.get(key)))
                            if key == 'MRLD':
                                meta_data_per_ROI.append(np.float32(size_metadata['breast_' + case_name][roi_folder + ' MRLD']/max_MRLD))# normalized with the largest diameter in the training set
                                
                                
                        meta_data.append(np.array(meta_data_per_ROI))
                        '''
                        Perform augmentation
                        '''                    
                        if if_aug > 0:
                           
                            # if_aug has to be 3 or 5
                            random_states = np.random.randint(0, 100, size=if_aug-1)# generate aug num -1 (flip does not need a random state)
                        
                            # print('random_states: ', random_states)
                            AUG = AugmentationMonaiGPU(temp_data_array, random_states, device)
                            
                            if if_balance:
                                if lab_data_per_ROI == 0:
                                    slc = [np.random.randint(0, if_aug)] 
                                else:
                                    aug_index = np.arange(0, if_aug, 1)
                                    slc = aug_index.tolist()
                            else:
                                aug_index = np.arange(0, if_aug, 1)
                                slc = aug_index.tolist()
                                                
                            aug_items = AUG.select_aug(slc)
                
                            # normalize the augmented images
                            for ii, aug_item in enumerate(aug_items):
                                all_case_names.append(case_name)
                                img_data.append(np.array(aug_item))   
                                lab_data.append(lab_data_per_ROI) 
                                
                                meta_data.append(np.array(meta_data_per_ROI))
                            
    '''
    Select the sequences based on given sequence names
    
    '''
    img_data = np.array(img_data)
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        print('Both DCE and DWI sequences were used!')
        all_sequences = all_DCE_sequences + all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE'] + sequences['DWIADC']]
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        print('Only DCE sequences were used!')
        all_sequences = all_DCE_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DCE']]
        
    elif len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        print('Only DWI sequences were used!')
        all_sequences = all_DWI_sequences
        indices = [all_sequences.index(seq) for seq in sequences['DWIADC']]

    selected_img_data = img_data[:, indices, :, :, :]
    selected_img_data = list(selected_img_data)    
    
    return selected_img_data, lab_data, meta_data, all_case_names


def mininum_distance_roc(tprs, fprs, thresholds):
    metric = np.sqrt((1-tprs)**2 + fprs**2)
    # index = np.argmin(metric)
    min_value = np.min(metric)  # Find the minimum value in the metric array
    min_indices = np.where(metric == min_value)[0]  # Find all indices where the metric equals the minimum value
    
    return thresholds[min_indices[-1]], tprs[min_indices[-1]], fprs[min_indices[-1]]  

def adjust_column_widths(sheet):
    """
    Adjust the column widths based on the length of the content in each column.
    """
    for column_cells in sheet.columns:
        max_length = 0
        column_letter = column_cells[0].column_letter  # Get the column letter (A, B, C, etc.)
        for cell in column_cells:
            try:
                if cell.value:
                    max_length = max(max_length, len(str(cell.value)))
            except:
                pass
        # Set the column width based on the maximum length found, with some padding
        adjusted_width = (max_length + 2)  # Add some extra padding
        sheet.column_dimensions[column_letter].width = adjusted_width
        
def autofit_excel_columns(filename):
    """
    Open an existing Excel file, auto-fit the column widths in each sheet, and save the changes.
    """
    # Load the workbook and keep formatting
    workbook = openpyxl.load_workbook(filename)

    # Loop through all the sheets in the workbook
    for sheetname in workbook.sheetnames:
        sheet = workbook[sheetname]
        adjust_column_widths(sheet)
    
    # Save the workbook with the updated column widths
    workbook.save(filename)


