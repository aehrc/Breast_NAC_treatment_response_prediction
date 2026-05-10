import torch
from torch.utils.data.dataset import Dataset
from data.utils import (import_all_image_sequences_using_gt_seg_dilation_seg,
                        import_all_image_sequences_using_gt_seg_dilation_seg_meta_data,
                        import_all_image_sequences_using_pred_seg_dilation_seg,
                        import_all_image_sequences_using_pred_seg_dilation_seg_test,  
                        import_all_image_sequences_using_pred_seg_dilation_seg_meta_data, 
                        import_all_image_sequences_using_pred_seg_dilation_seg_meta_data_test, 
                        )
import numpy as np
import random
    
class load_data_monai_using_gt_seg(Dataset):
    
    def __init__(self,  folder_path, meta_df, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.case_names = []     
        image, label, case_names = import_all_image_sequences_using_gt_seg_dilation_seg (folder_path, meta_df, sequences, device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.case_names = self.case_names + case_names

    def __getitem__(self, index):
        image = self.images[index]

        label = np.expand_dims(self.labels[index], axis=0)
        
        image = torch.from_numpy(image)
        label = torch.tensor(label)
         
        image = image.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count
    
    def get_case_names(self):
        return self.case_names
    
class load_data_monai_using_pred_seg(Dataset):
    
    def __init__(self,  folder_path, meta_df, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.case_names = []
             
        image, label, case_names = import_all_image_sequences_using_pred_seg_dilation_seg (folder_path, meta_df, sequences, device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.case_names = self.case_names + case_names
               
    def __getitem__(self, index):
        image = self.images[index]
       
        label = np.expand_dims(self.labels[index], axis=0)
        
        image = torch.from_numpy(image)
        label = torch.tensor(label)
         
        image = image.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count
    
    def get_case_names(self):
        return self.case_names
    
class load_data_monai_using_pred_seg_test(Dataset):
    
    def __init__(self,  folder_path, meta_df, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.case_names = []
             
        image, label, case_names = import_all_image_sequences_using_pred_seg_dilation_seg_test (folder_path, meta_df, sequences, device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.case_names = self.case_names + case_names
               
    def __getitem__(self, index):
        image = self.images[index]

        label = np.expand_dims(self.labels[index], axis=0)
        
        image = torch.from_numpy(image)
        label = torch.tensor(label)
         
        image = image.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count
    
    def get_case_names(self):
        return self.case_names
    
class load_multimodal_data_monai_using_gt_seg(Dataset):
    
    def __init__(self,  folder_path, meta_df, metadata_to_extract, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.meta_data = []
        self.case_names = []

        image, label, metadata, case_names = import_all_image_sequences_using_gt_seg_dilation_seg_meta_data (folder_path, meta_df, metadata_to_extract, sequences,
                                                                                          device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.meta_data = self.meta_data + metadata  
        self.case_names = self.case_names + case_names  
        
    def __getitem__(self, index):
        image = self.images[index]
        meta_data = self.meta_data[index]
        label = np.expand_dims(self.labels[index], axis=0)
        
        image = torch.from_numpy(image)
        meta_data = torch.from_numpy(meta_data)
        label = torch.tensor(label)
                 
        image = image.type(torch.FloatTensor)
        meta_data = meta_data.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, meta_data, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count 
    
    def get_case_names(self):
        return self.case_names
    
class load_multimodal_data_monai_using_pred_seg(Dataset):
    
    def __init__(self,  folder_path, meta_df, metadata_to_extract, size_info_path, training_size_info_path, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.meta_data = []
        self.case_names = []

        image, label, metadata, case_names = import_all_image_sequences_using_pred_seg_dilation_seg_meta_data (folder_path, meta_df, metadata_to_extract, 
                                                                                                      size_info_path, training_size_info_path,                                                                                                       
                                                                                                      sequences, device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.meta_data = self.meta_data + metadata    
        self.case_names = self.case_names + case_names  

    def __getitem__(self, index):
        image = self.images[index]
        meta_data = self.meta_data[index]
        label = np.expand_dims(self.labels[index], axis=0)
        
        image = torch.from_numpy(image)
        meta_data = torch.from_numpy(meta_data)
        label = torch.tensor(label)
                 
        image = image.type(torch.FloatTensor)
        meta_data = meta_data.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, meta_data, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count 
    
    def get_case_names(self):
        return self.case_names
    
class load_multimodal_data_monai_using_pred_seg_test(Dataset):
    
    def __init__(self,  folder_path, meta_df, metadata_to_extract, size_info_path, training_size_info_path, sequences, device, if_aug=0, if_maskout=False, if_balance = False):
        self.images = []
        self.labels = []
        self.meta_data = []
        self.case_names = []

        image, label, metadata, case_names = import_all_image_sequences_using_pred_seg_dilation_seg_meta_data_test (folder_path, meta_df, metadata_to_extract, 
                                                                                                      size_info_path, training_size_info_path,                                                                                                       
                                                                                                      sequences, device, if_aug, if_maskout, if_balance)
            
        self.images = self.images + image
        self.labels = self.labels + label
        self.meta_data = self.meta_data + metadata    
        self.case_names = self.case_names + case_names  

    def __getitem__(self, index):
        image = self.images[index]
        meta_data = self.meta_data[index]
        label = np.expand_dims(self.labels[index], axis=0)
               
        image = torch.from_numpy(image)
        meta_data = torch.from_numpy(meta_data)
        label = torch.tensor(label)
                 
        image = image.type(torch.FloatTensor)
        meta_data = meta_data.type(torch.FloatTensor)
        label = label.type(torch.FloatTensor)
             
        return image, meta_data, label

    def __len__(self):
        return len(self.images)
    
    def count_positive_samples(self):
        """Calculate the number of positive samples."""
       
        positive_count = sum(np.sum(label > 0) for label in self.labels)  # Adjust condition as per your data format
        return positive_count 
    
    def get_case_names(self):
        return self.case_names




