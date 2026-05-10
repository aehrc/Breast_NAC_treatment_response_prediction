import os
import sys
# Add the parent directory to the Python path
current_folder = os.path.dirname(os.path.abspath(__file__))
parent_folder_path = os.path.abspath(os.path.join(current_folder, '..'))
sys.path.append(parent_folder_path)
import time
import argparse
import json
import logging
import torch
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
from training.trainer_new import train_model

from networks.resnet import (Standard_ResNet_singlemodal_Pooling,                            
                             Standard_ResNet_multimodal_Pooling)

from networks.swinViT import (Standard_SwinViT_three_layer_singlemodal,
                              Standard_SwinViT_three_layer_multimodal)

from networks.ConNeXt import (Standard_ConvNeXt_singlemodal,
                              Standard_ConvNeXt_multimodal)

from networks.ConNeXt_batchnorm import (Standard_ConvNeXt_batchnorm_singlemodal,
                                        Standard_ConvNeXt_batchnorm_multimodal)

if __name__ == '__main__':
    
    start = time.time() 
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--Task_index', help = 'The index of the task it needs to run.', required=True)
    parser.add_argument('--Sequence_mode', help = 'Multi or single sequence', default='Multi_sequence')
    parser.add_argument('--fold', help='cross validation fold', type=int, default=0)
    parser.add_argument('--gt_or_pred', help='using gt segmentation or predicted segmentation', type=str, default="pred")
    parser.add_argument('--num_epoch', help='number of training epochs', type=int, default=100)
    parser.add_argument('--batch', help='batch size', type=int, default=6)
    parser.add_argument('--num_classes', help='Number of output channels (binary task: set to 1).', type=int, default=1)
    parser.add_argument('--aug', help='number of augmentation option', type=int, default=5)
    parser.add_argument('--lr', help='learning rate', type=float, default=1e-3)
    parser.add_argument('--loss_name', help='name of loss function', type=str, default="BCE_loss")
    parser.add_argument('--scheduler_type', help='name of lr scheduler', type=str, default="customized_exponential")
    parser.add_argument('--val_metric', help='either using validation loss or auc as the lr scheduler metric', type=str, default="auc")
    parser.add_argument('--if_dropout', help='enable dropout', action='store_true')
    parser.add_argument('--if_maskout', help='if mask out the tumour', action='store_true')
    parser.add_argument('--if_balance', help='if use a balanced augmentation', action='store_true')
        
    args = parser.parse_args()    
    learning_rate = args.lr
    batch = args.batch
    n_epochs = args.num_epoch
    
    # Define your root and data paths
    root_path = 'ROOT_PATH'
           
    if args.gt_or_pred=='gt':
        # using gt segmentation
        data_path = os.path.join(root_path, 'dataset_for_classification_gt_seg','train') 
        
        overall_config_path = os.path.join(root_path,'pcr_classification_using_gt_seg_results', args.Sequence_mode, 'Task_' + str(args.Task_index), 'configuration.json')
        
        with open(overall_config_path, "r") as file:
            overall_config = json.load(file)  # Load JSON data into a dictionary
          
        model_save_folder = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', args.Sequence_mode, 'Task_' + str(args.Task_index),'exp' + str(args.fold))
                                         
        
    elif args.gt_or_pred=='pred':
        # using predicted segmentation
        data_path = os.path.join(root_path, 'dataset_for_classification_pred_seg','train') 
        
        overall_config_path = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', args.Sequence_mode, 'Task_' + str(args.Task_index), 'configuration.json')
        
        with open(overall_config_path, "r") as file:
            overall_config = json.load(file)  # Load JSON data into a dictionary    
        
        model_save_folder = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', args.Sequence_mode, 'Task_' + str(args.Task_index), 'exp' + str(args.fold))
                                         
        
    if not os.path.exists(model_save_folder):        
        os.makedirs(model_save_folder)
        
    # Set up logging    
    log_path = os.path.join(model_save_folder, "log.txt")
    # Configure the logging
    logging.basicConfig(
        filename=log_path,
        filemode="a",  # Append mode
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO  # Set the logging level (e.g., INFO, DEBUG)
    )
    
    # Redirect stdout and stderr to the log file
    class StreamToLogger(object):
        def __init__(self, logger, level):
            self.logger = logger
            self.level = level

        def write(self, message):
            if message.strip():  # Avoid logging empty messages
                self.logger.log(self.level, message)

        def flush(self):
            pass  # No need to flush

    # Replace sys.stdout and sys.stderr with logging
    sys.stdout = StreamToLogger(logging.getLogger(), logging.INFO)
    sys.stderr = StreamToLogger(logging.getLogger(), logging.ERROR)
    
    # Log basic info
    logging.info("Starting training")
    logging.info(f'Model Type: {overall_config["network"]}')
    logging.info(f"Learning Rate: {learning_rate}, Epochs: {n_epochs}, Batch Size: {batch}")
    
    # Initialize the model
    logging.info("Initializing model")
        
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
    
    model_function = model_functions.get(overall_config["network"])
    
    if model_function is None:
        logging.error(f"Model type '{overall_config['network']}' not recognized.")
        exit(1)
    
    '''
    Build model
    '''   
    sequences = {'DCE': overall_config["selected DCE sequences"], 
                 'DWIADC': overall_config["selected DWIADC sequences"]}
   
    if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
        # using images from both DCE and DWI sequences
        model = model_function(num_channel1=len(sequences['DCE']), num_channel2=len(sequences['DWIADC']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=args.if_dropout)
        
    elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
        #using only images from DCE sequence
        model = model_function(num_channel=len(sequences['DCE']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=args.if_dropout)
        
    elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
        #using only images from DWI sequence
        model = model_function(num_channel=len(sequences['DWIADC']), filters=[16, 32, 64, 128], num_classes=args.num_classes, if_dropout=args.if_dropout)
        
    logging.info("Model initialized successfully")
    logging.info("Model Architecture:\n" + str(model))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # generate a config json file 
    config = {'network': overall_config["network"],
              'selected DCE sequences': overall_config["selected DCE sequences"],
              'selected DWIADC sequences': overall_config["selected DWIADC sequences"],
              'use groundtruth or predicted tumour mask': args.gt_or_pred,
              'loss function': args.loss_name,
              'initial lr': args.lr,
              'scheduler type': args.scheduler_type,
              'number of epoches': args.num_epoch,
              'batch number': args.batch,
              'if dropout': args.if_dropout,
              'if maskout': args.if_maskout,
              'if_balance': args.if_balance}
    
    with open(os.path.join(model_save_folder, "config.json"), "w") as file:
        json.dump(config, file, indent=4)  # `indent=4` makes each item appear on a new line
    
    logging.info("Configuration saved to JSON")
    
    # Load training and validation data       
    meta_df_path = os.path.join(root_path,'pcr_classification_split','cross_validation_splits_pcr.xlsx')
     
    train_meta_df = pd.read_excel(meta_df_path, sheet_name='Train' + str(args.fold))
    val_meta_df = pd.read_excel(meta_df_path, sheet_name='Val' + str(args.fold))
  
    # Set up tensorboard
    tensorboard_writer = SummaryWriter(log_dir= model_save_folder)
                 
    # Start training
    logging.info("Beginning training process")
        
    train_model(model, data_path, train_meta_df, val_meta_df, sequences, args.aug, 
                batch, n_epochs, learning_rate, args.loss_name, model_save_folder, tensorboard_writer, args.num_classes, device,
                args.gt_or_pred, args.if_maskout, args.if_balance, args.val_metric, args.scheduler_type)
                
    
      
    end = time.time()
    elapsed = end - start
    elapsed = round(elapsed, 2)
    logging.info(f"Training complete. Time elapsed: {elapsed} seconds or {elapsed / 60:.2f} minutes.")
    print(f"Training complete. Time elapsed: {elapsed} seconds or {elapsed / 60:.2f} minutes.")