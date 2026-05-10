import os
from glob import glob
import SimpleITK as sitk
import shutil
from natsort import natsorted
import numpy as np
import json
from datetime import datetime
from shutil import copy2
import math

def find_time_sequence(folder_names, time_point):
    
    time_sequence_folder = ''
    
    for f in folder_names:
        
        if f.find(time_point)!=-1:
            
            time_sequence_folder = f
            
            break
            
    return time_sequence_folder

def resample_2_ref_img (ref_image, image, if_label=False, default_value=-255):
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ref_image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    # resampler.SetDefaultPixelValue(0.0)    
    
    if if_label:
        # if it is a label mask
        resampler.SetDefaultPixelValue(default_value)
        
    resampler.SetTransform(sitk.Transform())
    
    return resampler    


def print_size_spacing_origin (img):
    
    size = img.GetSize()
    spacing = img.GetSpacing()
    origin = img.GetOrigin()
    
    print('Size: ')
    print(size)
    print('Spacing: ')
    print(spacing)
    print('Origin: ')
    print(origin)
    
def read_dcm_series(dcm_folder: str):
    """
    Read dicom series
    :param dcm_folder: original dicom folder
    :return: sitk Image
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dcm_folder)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    return image


def originize_DCE_volume (DCE_folder):
    
    dcms = os.listdir(DCE_folder)
    list_slice = []
    for d, dcm in enumerate(dcms):
        dcm_slice = sitk.ReadImage(DCE_folder + dcm)
        slice_location = float(dcm_slice.GetMetaData('0020|1041'))
        
        list_slice.append(slice_location)
        
    list_slice = np.unique(np.array(list_slice))
    
    return list_slice, len(dcms)


def find_sequence_folder (folder_list, name_of_sequence):
    sequence_folder = ''
    for f in folder_list:
        
        if f.find(name_of_sequence)!=-1:
            sequence_folder = f
            
            break
        
    return sequence_folder

def organize_time (acquisition_times):
    new_acquisition_time = []
    for acquisition_time in acquisition_times:
        
        decimal_idx = (acquisition_time.find('.'))
        # precision to nano-seconds 10e-6
        if decimal_idx!=-1:
            
            nano_sec = str(round(my_floor(float('0' + acquisition_time[decimal_idx:]), precision=6)*(10**6)))
            
            while len(nano_sec)<6:
                nano_sec = '0' + nano_sec
            
            T = acquisition_time[:decimal_idx]+ '.' + nano_sec
            
        else:
            
            T = acquisition_time + '.000000'
            
                      
        if len(T)!=6+1+6:
            raise ValueError("Time is not in the right format.")
            
        else:
            
            new_T = T[0:2] + ':' + T[2:4] + ':' + T[4:]
            new_acquisition_time.append(new_T)
       
    return new_acquisition_time

def initialize_data_folders (folder_path):
    
    if not os.path.exists(folder_path):
        
        os.makedirs(folder_path)
    else:
        shutil.rmtree(folder_path)
        os.makedirs(folder_path)

def extract_temporal_infor (temporal_infor_path):
    
    f = open(temporal_infor_path)
    
    temporal_infor = json.load(f)
    
    acquisition_times = temporal_infor['Acquisition time']
    acquisition_times = [i.strip() for i in acquisition_times]
    
    acquisition_times = organize_time (acquisition_times)
    
    start_time = datetime.strptime(acquisition_times[0], '%H:%M:%S.%f')
    
    temporal_resolution = [0.0]
    
    for AT in acquisition_times[1:]:
        
        
        end_time = datetime.strptime(AT, '%H:%M:%S.%f')
        
        diff = end_time - start_time
        
                       
        temporal_resolution.append(np.float32(round(diff.total_seconds())))
        
        
    return temporal_resolution

def find_2_closest_time_points (time_list, time_point):
    closest_2_value_idx = []
    
    if time_point >= max(time_list):
        idx_closest = sorted(range(len(time_list)), key=lambda i: abs(time_list[i]-time_point))
        closest_2_value_idx = sorted(idx_closest[0:2])
        
    else:
        upper = min([ i for i in range(len(time_list)) if time_list[i] >= time_point], key=lambda i:abs(time_list[i]-time_point))
        lower = min([ i for i in range(len(time_list)) if time_list[i] < time_point], key=lambda i:abs(time_list[i]-time_point))
        closest_2_value_idx = [lower, upper]
        
    return closest_2_value_idx

def sampling_DCEs (DCE_arrays, temporal_resolution, sample_times):
    
    sampled_DCEs = [DCE_arrays[0]]
   
    for s, sample_time in enumerate(sample_times[1:]):
        
        idx_closest = find_2_closest_time_points (temporal_resolution, sample_time)
        sampled_DCE = (sample_time-temporal_resolution[idx_closest[0]])*(DCE_arrays[idx_closest[1]]-DCE_arrays[idx_closest[0]])/(temporal_resolution[idx_closest[1]]-temporal_resolution[idx_closest[0]]) + DCE_arrays[idx_closest[0]]
        
        sampled_DCE[sampled_DCE<0] = 0
        
        sampled_DCEs.append(sampled_DCE)
        
    return sampled_DCEs

def generate_sample_times(first_time, interval, num):
    
    sample_times = [0, first_time]
    
    for i in range(1, num):
        
        sample_times.append(first_time + i*interval)
    
    return np.array(sample_times).astype(np.float32)

def my_floor(a, precision=0):
    return np.round(a - 0.5 * 10**(-precision), precision)
    
def sample_and_save_DCE_data_in_nnunet_format_3volumes (case_path, case_list, image_save_path, mask_save_path, 
                                               time_point = 'T0', sample_times = [0.0, 150.0, 450.0], which_mask = 'FTV'):
    ''' 
    This function will save sampled DCE images, and FTV mask as the label for nnUnet.
    
    '''
    for c, case in enumerate(case_list):
        print(case)
            
        time_folders = natsorted(os.listdir(os.path.join(case_path, case)))    
        time_sequence_folder = find_time_sequence(time_folders, time_point)
        
        # ********************** Load raw DCE images *********************************
        
        DCE_folder_path = os.path.join(case_path, case, time_sequence_folder, 'DCE_whole')
        DCE_image_names = natsorted(os.listdir(DCE_folder_path))  
        DCE_images = []        
        DCE_0 = None
        for d, DCE_image_name in enumerate(DCE_image_names):
            
            DCE_image_path = os.path.join(DCE_folder_path, DCE_image_name, DCE_image_name + '.nii.gz')
            
            if os.path.exists(DCE_image_path):
                                     
                im_sitk = sitk.ReadImage(DCE_image_path) 
                im_sitk = sitk.Cast(im_sitk, sitk.sitkFloat32)# cast to float32
                im = sitk.GetArrayFromImage(im_sitk)
               
                DCE_images.append(im)
                
                if d ==0 :
                    DCE_0 = im_sitk
            else:
                print(DCE_image_path + 'does not exist!')
                break
                        
        # ******************** Load temporal information **************************************
        
        temporal_infor = extract_temporal_infor (os.path.join(case_path, case, time_sequence_folder, 'DCE_temporal_infor.json'))
        
        # ******************** Sample DCE *************************************************
        
        sampled_DCEs = sampling_DCEs (DCE_images, temporal_infor, sample_times)
                                       
        # *****************************Do subtraction and save it into the destination folder*******************************
              
        for nn in range(0,len(sampled_DCEs)):
            if nn==0:
                print("DCE0 original Pixel ID Type as String:", DCE_0.GetPixelIDTypeAsString())
                img_save_name = os.path.join(image_save_path, 'breastDCE_' + format(c, '03d') + '_000' + str(nn) + '.nii.gz')
                sitk.WriteImage(DCE_0, img_save_name)
            else:
                sub = np.subtract(sampled_DCEs[nn], sampled_DCEs[0])
                sub[sub<0] = 0
                sub_sitk = sitk.GetImageFromArray(sub)
                sub_sitk.CopyInformation(DCE_0)
                print("Final subtraction DCE Pixel ID Type as String:", sub_sitk.GetPixelIDTypeAsString())
                img_save_name = os.path.join(image_save_path, 'breastDCE_' + format(c, '03d') + '_000' + str(nn) + '.nii.gz')
                              
                sitk.WriteImage(sub_sitk, img_save_name)
            
        # ********************** Load DCE analysis mask *************************
      
        analysis_mask_path = os.path.join(case_path, case, time_sequence_folder, 'Analysis Mask whole', 'mask.nii.gz')
        mask = sitk.ReadImage(analysis_mask_path)
        mask_np = sitk.GetArrayFromImage(mask)
        
        if which_mask == 'FTV':
            
            FTV_np = (mask_np == 0).astype(np.uint8)
            FTV = sitk.GetImageFromArray(FTV_np)
            FTV.CopyInformation(mask)
            print("FTV mask Pixel ID Type as String:", FTV.GetPixelIDTypeAsString())        
            FTV = sitk.Cast(FTV, sitk.sitkUInt8)
            FTV_save_name = mask_save_path + 'breastDCE_' + format(c, '03d') + '.nii.gz'
            sitk.WriteImage(FTV, FTV_save_name)

        
def sample_and_save_DWIADC_data_in_nnunet_format ( case_path, case_list, image_save_path, mask_save_path, time_point = 'T0'):
    
    b_values = [0, 100, 600, 800]
     
    for c, case in enumerate(case_list):
        print(case)
        time_folders = natsorted(os.listdir(case_path + case + '/'))    
        time_sequence_folder = find_time_sequence(time_folders, time_point)
                
        DWI_folder_path = case_path + case + '/' + time_sequence_folder + '/DWI_whole_resampled/'
        ADC_folder_path = case_path + case + '/' + time_sequence_folder + '/ADC_whole_resampled/'
        DWI_mask_path = case_path + case + '/' + time_sequence_folder + '/DWI_whole_MASK_resampled/'
        

        for b, b_value in enumerate(b_values):
            
            DWI_path = DWI_folder_path + 'DWI_b' + str(b_value) + '.nii.gz'
            
            if not os.path.exists(DWI_path):
                print(DWI_path + ' does not exist!')
                
            else:
                dwi_save_path = image_save_path + 'breastDWIADC_' + format(c, '03d') + '_000' + str(b) + '.nii.gz'
                copy2(DWI_path, dwi_save_path)
         
        ADC_path = ADC_folder_path + 'ADC.nii.gz'
        ADC_save_path = image_save_path + 'breastDWIADC_' + format(c, '03d') + '_0004.nii.gz'
        copy2(ADC_path, ADC_save_path)
        
        DWI_mask_path = DWI_mask_path + 'mask.nii.gz'
        msk_save_path = mask_save_path + 'breastDWIADC_' + format(c, '03d') + '.nii.gz'
        copy2(DWI_mask_path, msk_save_path)
           
    
    
    