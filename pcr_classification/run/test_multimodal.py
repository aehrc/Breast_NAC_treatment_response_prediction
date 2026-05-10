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
import torch
from torch.utils.data import DataLoader
import pandas as pd
from networks.multimodal_classification import Multimodal_pcr_classifier_single_image_sequence, Multimodal_pcr_classifier_multi_image_sequences
from data.Custom_data_loader import load_multimodal_data_monai_using_gt_seg, load_multimodal_data_monai_using_pred_seg_test
from testing.predict_multimodal import test_model

if __name__ == '__main__':
    
    start = time.time() 
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--Task_index', help = 'The index of the task it needs to run.', required=True)
    parser.add_argument('--Sequence_mode', help = 'Multi or single sequence', default='Multi_sequence_modal')
    parser.add_argument('--mdl_name', help='model name', type=str, default='model_best.pth')
    parser.add_argument('--gt_or_pred', help='using gt segmentation or predicted segmentation', type=str, default="pred") 
    parser.add_argument('--metadata_to_extract', nargs='+', help='List of selected meta data')
    parser.add_argument('--num_classes', help='number of classes', type=int, default=1)
    parser.add_argument('--predict_file_name', help='prediction file name', type=str, default='Prediction.xlsx')
    
    args = parser.parse_args()    
       
    '''
    Build model
    '''    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
       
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
                
    if not os.path.exists(prediction_save_folder):        
        os.makedirs(prediction_save_folder, exist_ok=True)
        
    with open(os.path.join(train_results_path, 'exp0', 'config.json'), "r") as file:
        config = json.load(file)  # Converts JSON into a Python dictionary
    
    meta_df_path = os.path.join(root_path,'pcr_classification_split','test_cases_pcr.xlsx')
     
    test_meta_df = pd.read_excel(meta_df_path, sheet_name='test')
  
    sequences = {'DCE': config["selected DCE sequences"], 
                 'DWIADC': config["selected DWIADC sequences"]}
   
    print('initiate model')
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        
        model = Multimodal_pcr_classifier_multi_image_sequences(img_enc_name=config["network"], 
                                          img_enc_channel1=len(sequences['DCE']), 
                                          img_enc_channel2=len(sequences['DWIADC']), 
                                          img_enc_filters=[16, 32, 64, 128], meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                                          num_classes=args.num_classes, if_dropout=config["if dropout"])
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        
        model = Multimodal_pcr_classifier_single_image_sequence(img_enc_name=config["network"], 
                                          img_enc_channel=len(sequences['DCE']),
                                          img_enc_filters=[16, 32, 64, 128], meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                                          num_classes=args.num_classes, if_dropout=config["if dropout"])
        
    elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        
        model = Multimodal_pcr_classifier_single_image_sequence(img_enc_name=config["network"], 
                                          img_enc_channel=len(sequences['DWIADC']),
                                          img_enc_filters=[16, 32, 64, 128], meta_data_enc_input_dim=11, meta_data_enc_latent_dim=4,
                                          num_classes=args.num_classes, if_dropout=config["if dropout"])    
        
        
    if args.gt_or_pred=='gt':
        
        test_dataset = load_multimodal_data_monai_using_gt_seg(data_path, test_meta_df, args.metadata_to_extract,
                                                               sequences, device, if_aug = 0, if_maskout=config["if maskout"])
                                  
        
    if args.gt_or_pred=='pred':
        size_info_path = os.path.join(root_path, 'VOI_extraction_pred_segmentation', 'All_size_info_test.json')
        training_size_info_path = os.path.join(root_path, 'VOI_extraction_pred_segmentation', 'All_size_info_train.json')
        test_dataset = load_multimodal_data_monai_using_pred_seg_test(data_path, test_meta_df, args.metadata_to_extract, size_info_path, training_size_info_path, 
                                                                 sequences, device, if_aug = 0, if_maskout=config["if maskout"])
                                      
    test_dataLoader = DataLoader(
        dataset = test_dataset,
        batch_size = 1,
        shuffle = False
    )
    print('Number of testing images: ', len(test_dataset))
           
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
                # example sample_names:
                # ['000__TP', '000__FP1', '000__FP2', '001__TP', ...]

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
                           
             
    end = time.time()
    elapsed = end - start
    elapsed = round(elapsed, 2)
    print("Running took " + str(elapsed) + " secs or " + str(elapsed/60) + " mins in total")