import os
import sys
import json
# Add the parent directory to the Python path
current_folder = os.path.dirname(os.path.abspath(__file__))
parent_folder_path = os.path.abspath(os.path.join(current_folder, '..'))
sys.path.append(parent_folder_path)
import time
import argparse
import numpy as np
import shutil
import torch
from torch.utils.data import DataLoader

from networks.resnet import (Standard_ResNet_singlemodal_Pooling,                            
                             Standard_ResNet_multimodal_Pooling)

from networks.swinViT import (Standard_SwinViT_three_layer_singlemodal,
                              Standard_SwinViT_three_layer_multimodal)

from networks.ConNeXt import (Standard_ConvNeXt_singlemodal,
                              Standard_ConvNeXt_multimodal)
                            
from networks.ConNeXt_batchnorm import (Standard_ConvNeXt_batchnorm_singlemodal,
                                        Standard_ConvNeXt_batchnorm_multimodal)
                                        
import pandas as pd
from data.Custom_data_loader import load_data_monai_using_gt_seg, load_data_monai_using_pred_seg
from testing.predict import test_model

if __name__ == '__main__':
    
    start = time.time() 
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--Task_index', help = 'The index of the task it needs to run.', required=True)
    parser.add_argument('--Sequence_mode', help = 'Multi or single sequence', default='Multi_sequence')
    parser.add_argument('--mdl_name', help='model name', type=str, default='model_best.pth')
    parser.add_argument('--gt_or_pred', help='using gt segmentation or predicted segmentation', type=str, default="pred") 
    parser.add_argument('--num_classes', help='number of classes', type=int, default=1)
    parser.add_argument('--predict_file_name', help='prediction file name', type=str, default='Val_Prediction.xlsx')
        
    args = parser.parse_args()    
    
    # Mapping of model types to functions
    model_functions = {    
        "Standard_ResNet_singlemodal_Pooling": Standard_ResNet_singlemodal_Pooling,
        "Standard_SwinViT_three_layer_singlemodal": Standard_SwinViT_three_layer_singlemodal,
        "Standard_ConvNeXt_singlemodal": Standard_ConvNeXt_singlemodal,
        "Standard_ConvNeXt_multimodal": Standard_ConvNeXt_multimodal,
       
        "Standard_ResNet_multimodal_Pooling": Standard_ResNet_multimodal_Pooling,
        "Standard_SwinViT_three_layer_multimodal": Standard_SwinViT_three_layer_multimodal,
        "Standard_ConvNeXt_batchnorm_singlemodal": Standard_ConvNeXt_batchnorm_singlemodal,
        "Standard_ConvNeXt_batchnorm_multimodal": Standard_ConvNeXt_batchnorm_multimodal,
    }
              
    root_path = 'ROOT_PATH'
    
    if args.gt_or_pred=='gt':
        data_path = os.path.join(root_path, 'dataset_for_classification_gt_seg','train') 
        prediction_save_folder = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', 
                                              args.Sequence_mode, 'Task_' + str(args.Task_index), 'validation')
        
        train_results_path = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', 
                                          args.Sequence_mode, 'Task_' + str(args.Task_index))
        
    elif args.gt_or_pred=='pred':
        data_path = os.path.join(root_path, 'dataset_for_classification_pred_seg','train') 
        prediction_save_folder = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', 
                                              args.Sequence_mode, 'Task_' + str(args.Task_index), 'validation')
        
        train_results_path = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', 
                                          args.Sequence_mode, 'Task_' + str(args.Task_index))
        
    with open(os.path.join(train_results_path, 'exp0', 'config.json'), "r") as file:
        config = json.load(file)  # Converts JSON into a Python dictionary
  
    sequences = {'DCE': config["selected DCE sequences"], 
                 'DWIADC': config["selected DWIADC sequences"]}
   
    print('Initiate model')
    
    model_function = model_functions.get(config["network"])
    
    '''
    Build model
    '''    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        # using images from both DCE and DWI sequences
        model = model_function(num_channel1=len(sequences['DCE']), num_channel2=len(sequences['DWIADC']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=config["if dropout"])
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        #using only images from DCE sequence
        model  = model_function( num_channel=len(sequences['DCE']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=config["if dropout"])
        
    elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        #using only images from DWI sequence
        model  = model_function( num_channel=len(sequences['DWIADC']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=config["if dropout"])

    os.makedirs(prediction_save_folder, exist_ok=True)  # Create a new empty folder
                
    performance_excel_path = os.path.join(prediction_save_folder, args.predict_file_name)

    meta_df_path = os.path.join(root_path,'meta_data_classification','cross_validation_splits_pcr.xlsx')
    with pd.ExcelWriter(performance_excel_path) as writer_test:
                       
        for fold in range(0,5):

            print('Load out of fold validation data')
            val_meta_df = pd.read_excel(meta_df_path, sheet_name='Val' + str(fold))
            if args.gt_or_pred=='gt':
                val_dataset = load_data_monai_using_gt_seg(data_path, val_meta_df, sequences, device, if_aug = 0, if_maskout=config["if maskout"])
                
            if args.gt_or_pred=='pred':
                val_dataset = load_data_monai_using_pred_seg(data_path, val_meta_df, sequences, device, if_aug = 0, if_maskout=config["if maskout"])
            
            val_dataLoader = DataLoader(
                dataset = val_dataset,
                batch_size = 1,
                shuffle = False
            )
            val_cases = val_dataset.get_case_names()
            print('Number of out of fold validation images: ', len(val_dataset))

            if args.mdl_name.find('auc')!=-1:
                
                if os.path.exists(os.path.join(train_results_path, 'exp' + str(fold), args.mdl_name)):
                    
                    checkpoint_path = os.path.join(train_results_path, 'exp' + str(fold), args.mdl_name)
                    
                else: 
                    
                    checkpoint_path = os.path.join(train_results_path, 'exp' + str(fold), 'model_best_val_loss.pth')
            else:
                
                checkpoint_path = os.path.join(train_results_path, 'exp' + str(fold), args.mdl_name)
            # Load the checkpoint
            checkpoint = torch.load(checkpoint_path)
            
            # Extract only the model weights
            model_state_dict = checkpoint['model_state_dict']

            model.to(device)
            model.load_state_dict(model_state_dict)#, map_location=torch.device('cpu')
            model.eval()
                         
            val_preds = test_model (val_dataLoader, model, sequences, device)
                                        
            val_preds = np.array(val_preds)            
            
            val_performance_dict = {
                                     'Formatted Index': val_cases,
                                    }
            
            val_performance_dict['Pred prob'] = list(val_preds)
            
            val_performance = pd.DataFrame(val_performance_dict)
            val_performance.to_excel(writer_test, sheet_name='Val'+str(fold), index=False) 
       
        
    end = time.time()
    elapsed = end - start
    elapsed = round(elapsed, 2)
    print("Running took " + str(elapsed) + " secs or " + str(elapsed/60) + " mins in total")