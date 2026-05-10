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
from data.Custom_data_loader import load_data_monai_using_gt_seg, load_data_monai_using_pred_seg_test
from testing.predict import test_model

if __name__ == '__main__':
    
    start = time.time() 
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--Task_index', help = 'The index of the task it needs to run.', required=True)
    parser.add_argument('--Sequence_mode', help = 'Multi or single sequence', default='Multi_sequence')
    parser.add_argument('--mdl_name', help='model name', type=str, default='model_best.pth')
    parser.add_argument('--gt_or_pred', help='using gt segmentation or predicted segmentation', type=str, default="pred") 
    parser.add_argument('--num_classes', help='number of classes', type=int, default=1)
    parser.add_argument('--predict_file_name', help='prediction file name', type=str, default='Prediction.xlsx')
        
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
        data_path = os.path.join(root_path, 'dataset_for_classification_gt_seg','test') 
        prediction_save_folder = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', 
                                              args.Sequence_mode, 'Task_' + str(args.Task_index), 'prediction')
        
        train_results_path = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', 
                                          args.Sequence_mode, 'Task_' + str(args.Task_index))
        
    elif args.gt_or_pred=='pred':
        data_path = os.path.join(root_path, 'dataset_for_classification_pred_seg','test') 
        prediction_save_folder = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', 
                                              args.Sequence_mode, 'Task_' + str(args.Task_index), 'prediction')
        
        train_results_path = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', 
                                          args.Sequence_mode, 'Task_' + str(args.Task_index))
        
    with open(os.path.join(train_results_path, 'exp0', 'config.json'), "r") as file:
        config = json.load(file)  # Converts JSON into a Python dictionary
        
    meta_df_path = os.path.join(root_path,'pcr_classification_split','test_cases_pcr.xlsx')
     
    test_meta_df = pd.read_excel(meta_df_path, sheet_name='test')
  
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
                
    print('Load testing data')
    
    if args.gt_or_pred=='gt':
        test_dataset = load_data_monai_using_gt_seg(data_path, test_meta_df, sequences, device, if_aug = 0, if_maskout=config["if maskout"])
        
    if args.gt_or_pred=='pred':
        test_dataset = load_data_monai_using_pred_seg_test(data_path, test_meta_df, sequences, device, if_aug = 0, if_maskout=config["if maskout"])
    
    test_dataLoader = DataLoader(
        dataset = test_dataset,
        batch_size = 1,
        shuffle = False
    )
    print('Number of testing images: ', len(test_dataset))
        
    # if os.path.exists(prediction_save_folder):
    #     shutil.rmtree(prediction_save_folder)  # Remove the existing folder and its contents

    os.makedirs(prediction_save_folder, exist_ok=True)  # Create a new empty folder
                
    performance_excel_path = os.path.join(prediction_save_folder, args.predict_file_name)
    with pd.ExcelWriter(performance_excel_path) as writer_test:
                       
        for fold in range(0,5):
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
                         
            test_preds = test_model (test_dataLoader, model, sequences, device)
                                        
            test_preds = np.array(test_preds)

            if args.gt_or_pred == 'gt':
                test_performance_dict = {
                    'Original Index': test_meta_df['Original Index'].tolist(),
                    'Formatted Index': test_meta_df['Formatted Index'].tolist(),
                    'Patient ID': test_meta_df['Patient ID'].tolist(),
                    'Pred prob': list(test_preds),
                }

                test_performance = pd.DataFrame(test_performance_dict)

            else:   # pred mode, ROI-level samples
                sample_names = test_dataset.get_case_names()

                export_rows = []

                for sample_name, pred_prob in zip(sample_names, test_preds):

                    # split ROI sample id
                    case_name, roi_name = sample_name.split('__')

                    # find the matching row in test_meta_df
                    matched_row = test_meta_df[test_meta_df['Formatted Index'] == int(case_name)].iloc[0]

                    row_dict = {
                        'Original Index': matched_row['Original Index'],
                        'Formatted Index': matched_row['Formatted Index'],
                        'Patient ID': matched_row['Patient ID'],
                        'ROI folder': roi_name,
                        'Sample name': sample_name,
                        'Pred prob': pred_prob,
                    }

                    export_rows.append(row_dict)

                test_performance = pd.DataFrame(export_rows)
            
            test_performance.to_excel(writer_test, sheet_name='Test'+str(fold), index=False) 
                   
        
    # writer_test.close()
       
        
    end = time.time()
    elapsed = end - start
    elapsed = round(elapsed, 2)
    print("Running took " + str(elapsed) + " secs or " + str(elapsed/60) + " mins in total")