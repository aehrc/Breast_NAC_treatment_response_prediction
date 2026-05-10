import os
import torch
from torch import nn
import numpy as np
import random
import torch.optim as optim
from sklearn import metrics
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, CosineAnnealingLR, LambdaLR, ExponentialLR
from functools import partial
import matplotlib.pyplot as plt
from data.utils import split_dataframe_into_chunks
from torch.utils.data import DataLoader
from data.Custom_data_loader import load_multimodal_data_monai_using_gt_seg, load_multimodal_data_monai_using_pred_seg
import torch.nn.functional as F
from networks.losses import (BinaryCrossEntropyLoss, FocalLoss, TopKLoss, WeightedTopKLoss,
                             AUROCLoss, HingeAUC, ROCAUCSurrogateLoss, SquaredHingeAUC, APLoss,
                             CombinedBCELossAUROCLoss, CombinedFocalLossAUROCLoss, CombinedTopKLossAUROCLoss)
from torch.optim.lr_scheduler import _LRScheduler


# Lambda function to implement polynomial decay
def polynomial_lr(epoch, max_epochs, power):
    return (1 - epoch / max_epochs) ** power

class CustomExponentialLR(_LRScheduler):
    def __init__(self, optimizer, gamma, min_lr, last_epoch=-1):#, verbose=True
        self.gamma = gamma
        self.min_lr = min_lr
        super(CustomExponentialLR, self).__init__(optimizer, last_epoch)#, verbose
    
    def get_lr(self):
        # Compute new learning rates while ensuring they stay above the minimum
        return [max(base_lr * self.gamma ** self.last_epoch, self.min_lr) for base_lr in self.base_lrs]

def save_checkpoint(state, filename="checkpoint.pth.tar"):
    torch.save(state, filename)

def load_checkpoint(checkpoint_path, net, optimizer, scheduler, device=None):
    checkpoint = torch.load(checkpoint_path,map_location=device)
    net.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    best_val_loss = checkpoint['best_val_loss']
    best_val_auc = checkpoint.get('best_val_auc', 0.0)
    train_losses = checkpoint.get('train_losses', [])
    val_losses = checkpoint.get('val_losses', [])
    return net, optimizer, scheduler, epoch, best_val_loss, best_val_auc, train_losses, val_losses

def initialize_weights(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv3d):
        # Use He initialization for conv layers with ReLU activation
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        # Use Xavier initialization for fully connected layers
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm3d):
        # BatchNorm weights to 1 and biases to 0
        nn.init.constant_(m.weight, 1)
        nn.init.zeros_(m.bias)
        
    # print('Model initialization completed.')
    
def set_seed(seed=42):
    # Set the seed for Python's built-in random module
    random.seed(seed)
    
    # Set the seed for NumPy
    np.random.seed(seed)
    
    # Set the seed for PyTorch
    torch.manual_seed(seed)
    
    # If using GPU, set the seed for CUDA operations (if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
        
    # Ensure that PyTorch operations are deterministic on the given hardware (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_model(net, data_path, train_meta_df, val_meta_df, metadata_to_extract, size_info_path, training_size_info_path, sequences, num_aug, 
                batchSize, n_epochs, lr_rate, loss_name, model_save_path, tensorboard_writer, num_class, device,                 
                gt_or_pred = 'pred', if_maskout=False, if_balance=False, val_metric='loss', scheduler_type='reduce_lr_on_plateau', resume=False, checkpoint_path=None):
    """
    Trainer function for training a model with a dynamically selected loss function.

    Args:
        net: The model to train.
        data_path: Path to the data directory.
        train_meta_df: DataFrame with training metadata.
        val_meta_df: DataFrame with validation metadata.
        
        sequences: List of sequences to use.
        num_aug: Number of augmentations to apply.
        batchSize: Batch size for training.
        n_epochs: Number of epochs to train.
        lr_rate: Learning rate for the optimizer.
        loss_name (str): Name of the loss function to use ('bce', 'focal', or 'topk').
        model_save_path: Path to save the model checkpoints.
        tensorboard_writer: TensorBoard writer for logging.
        num_class: Number of classes in the dataset.
        device: Device to use for training ('cuda' or 'cpu').
        resume (bool): Whether to resume training from a checkpoint.
        checkpoint_path: Path to the checkpoint file (if resuming).
        loss_kwargs: Additional keyword arguments for the loss function.
        
        ***size_info_path and training_size_info_path should be passed as  '' if gt segmentation is used.
    """
    
    set_seed(42)
    # Dictionary mapping string names to loss classes
    LOSS_FUNCTIONS = {
        'BCE_loss': lambda: BinaryCrossEntropyLoss(), 
        'Weighted_BCE_loss': lambda: BinaryCrossEntropyLoss(pos_weight=torch.tensor([2.0], device=device)), 
        'Focal_loss': lambda: FocalLoss(alpha=0.25, gamma=2),  # Fixed alpha and gamma values
        'Topk_loss': lambda: TopKLoss(k=4), # Fixed k value for top-k loss
        'Weighted_TopK_Loss': lambda: WeightedTopKLoss(k=4, pos_weight=3.0),
        'AUROC_loss': lambda: AUROCLoss(),  # AUC Maximization Loss
        'Hinge_AUC_loss': lambda: HingeAUC(margin=1.0),  # Hinge Loss with margin
        'ROC_AUC_Surrogate_loss': lambda: ROCAUCSurrogateLoss(),  # ROC-AUC Surrogate Loss
        'Squared_Hinge_AUC_loss': lambda: SquaredHingeAUC(margin=1.0),  # Squared Hinge Loss with margin
        'AP_loss': lambda: APLoss(),  # Average Precision (AP) Loss
        'CombinedBCELossAUROCLoss': lambda: CombinedBCELossAUROCLoss(),
        'CombinedFocalLossAUROCLoss': lambda: CombinedFocalLossAUROCLoss(),
        'CombinedTopKLossAUROCLoss': lambda: CombinedTopKLossAUROCLoss(),
    } 
     # Ensure the provided loss name is valid
    if loss_name not in LOSS_FUNCTIONS:
        raise ValueError(f"Invalid loss function name '{loss_name}'. Available options are {list(LOSS_FUNCTIONS.keys())}.")

    # Instantiate the loss function
    loss = LOSS_FUNCTIONS[loss_name]()
    
    # loss = nn.BCELoss()#nn.CrossEntropyLoss()
    optimizer = optim.AdamW(net.parameters(), lr=lr_rate, weight_decay=0.01)  # AdamW with weight decay
    
    # Determine scheduler and parameters
    final_lr = 1e-7#1e-5
    if scheduler_type == "step_lr":
        step_size = 10
        gamma = (final_lr / lr_rate) ** (step_size / n_epochs)
        scheduler_params = {"step_size": step_size, "gamma": gamma}
        scheduler = StepLR(optimizer, **scheduler_params)
        
    elif scheduler_type == "reduce_lr_on_plateau":
        patience = 5
        factor = 0.1#(final_lr / lr_rate) ** (patience / n_epochs)
        if val_metric=='loss':
            scheduler_params = {"factor": factor, "patience": patience, "mode": "min", "min_lr": final_lr, "verbose": True}# the min_lr was initially 1e-7
            
        elif val_metric=='auc':
            scheduler_params = {"factor": factor, "patience": patience, "mode": "max", "min_lr": final_lr, "verbose": True}
         
        else:
            raise ValueError('Invalid validation metric!')
            
        scheduler = ReduceLROnPlateau(optimizer, **scheduler_params)
        
    elif scheduler_type == "cosine":
        
        scheduler_params = {"T_max": 100, "eta_min": final_lr}
        scheduler = CosineAnnealingLR(optimizer, **scheduler_params)
        
    elif scheduler_type == "polynomial":
        # Use partial to pre-fill arguments for the polynomial function
        polynomial_lr_with_args = partial(polynomial_lr, max_epochs=n_epochs, power=0.9)
        scheduler_params = {"lr_lambda": polynomial_lr_with_args}
        scheduler = LambdaLR(optimizer, **scheduler_params)
        
    elif scheduler_type == "exponential":
        gamma = 0.8#np.power(final_lr / lr_rate, 1/n_epochs)
        scheduler_params = {"gamma": gamma}
        scheduler = ExponentialLR(optimizer, **scheduler_params)
        
    elif scheduler_type == "customized_exponential":
        gamma = 0.7#np.power(final_lr / lr_rate, 1/n_epochs)        
        scheduler = CustomExponentialLR(optimizer, gamma=gamma, min_lr=final_lr)
        
    else:
        raise ValueError('Scheduler is not defined!')
        # scheduler = None  # If no scheduler is specified
        
    start_epoch = 1    
    # To track the best validation loss
    best_val_loss = float('inf')
    best_val_auc = 0
    # Initialize loss history lists
    train_losses = []
    val_losses = []
    
    if resume and checkpoint_path:
        net, optimizer, scheduler, start_epoch, best_val_loss, best_val_auc, train_losses, val_losses = \
            load_checkpoint(checkpoint_path, net, optimizer, scheduler, device=device)
        start_epoch += 1
        print(f"Resuming training from epoch {start_epoch} | best_val_loss={best_val_loss:.4f}, best_val_auc={best_val_auc:.4f}")

    # Plot the losses
    plt.figure(figsize=(10, 5))
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")    
    
    if gt_or_pred =='gt':
        train_dataset = load_multimodal_data_monai_using_gt_seg(data_path, train_meta_df, metadata_to_extract, sequences, device,
                                  if_aug = num_aug, if_maskout=if_maskout, if_balance=if_balance)
        val_dataset = load_multimodal_data_monai_using_gt_seg(data_path, val_meta_df, metadata_to_extract, sequences, device,
                                if_aug = 0, if_maskout=if_maskout, if_balance=if_balance)
        
    if gt_or_pred =='pred':
        train_dataset = load_multimodal_data_monai_using_pred_seg(data_path, train_meta_df, metadata_to_extract, size_info_path, training_size_info_path, 
                                                                  sequences, device, if_aug = num_aug, if_maskout=if_maskout, if_balance=if_balance)
        val_dataset = load_multimodal_data_monai_using_pred_seg(data_path, val_meta_df, metadata_to_extract, size_info_path, training_size_info_path, 
                                                                sequences, device, if_aug = 0, if_maskout=if_maskout, if_balance=if_balance)
    
    total_train_cases = len(train_dataset)
    positive_train_cases = train_dataset.count_positive_samples()
    print(f"Training Dataset: Total Cases = {total_train_cases}, Positive Cases = {positive_train_cases}")    
    
    total_val_cases = len(val_dataset)
    positive_val_cases = val_dataset.count_positive_samples()
    print(f"Validation Dataset: Total Cases = {total_val_cases}, Positive Cases = {positive_val_cases}")
        
    train_dataloader = DataLoader(
        dataset = train_dataset,
        batch_size = batchSize,
        shuffle = True,
        # num_workers=4 
    )
        
    val_dataloader = DataLoader(
        dataset = val_dataset,
        batch_size = batchSize,
        shuffle = False,
        # num_workers=4 
    )
    
    # net.apply(initialize_weights)
    # Apply this initialization function only to layers outside of the SwinTransformer branches   
    for name, module in net.named_children():
        if "Swin_branch" not in name:  # Avoid applying to SwinTransformer branches
            module.apply(initialize_weights)
    
    for epoch in range(start_epoch, n_epochs + 1):
        
        print('Training epoch: ' + str(epoch))
                
        Train_loss = []
        # set the network to training
        net.train()
            
        for step, (image, meta_data, label) in enumerate(train_dataloader): 
            
            optimizer.zero_grad()
            
            image = image.to(device)
            meta_data = meta_data.to(device)
            label = label.to(device)
   
            if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
                
                img_input_1 = image[:, :len(sequences['DCE']), :, :, :]
                img_input_2 = image[:, len(sequences['DCE']):, :, :, :]
                
                pred = net.forward(img_input_1, img_input_2, meta_data) 
                
            elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
                
                pred = net.forward(image, meta_data) 
                
            elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
                
                pred = net.forward(image, meta_data) 
            
            train_loss = loss(pred, label)
            
            Train_loss.append(train_loss.item())
                   
            print('[epoch %5d, step: %d, loss_name: %s, loss = %f]' 
                    % (epoch, step + 1, loss_name, train_loss.item()))
                        
            train_loss.backward()           
            optimizer.step()
        
        avg_train_loss = np.average(Train_loss)
        train_losses.append(avg_train_loss)  # Append to the list
        # Log the training CE loss in tensorboard
        tensorboard_writer.add_scalar("loss/train", np.average(Train_loss), epoch)
            
        print('validation at epoch: ' + str(epoch)) 
       
        net.eval() 
            
        Val_auc = 0
        Val_pred = []
        Val_label = []
        Val_loss = []
              
        with torch.no_grad():
            
            for j, (val_image, val_meta_data, val_label) in enumerate(val_dataloader):
                               
                val_image = val_image.to(device)
                val_meta_data = val_meta_data.to(device)
                val_label = val_label.to(device)
               
                if len(sequences['DCE'])>0 and len(sequences['DWIADC'])>0:
                    
                    val_img_input_1 = val_image[:, :len(sequences['DCE']), :, :, :]
                    val_img_input_2 = val_image[:, len(sequences['DCE']):, :, :, :]
                                    
                    val_pred = net(val_img_input_1, val_img_input_2, val_meta_data)
                    
                elif len(sequences['DCE'])>0 and len(sequences['DWIADC'])==0:
                    
                    val_pred = net(val_image, val_meta_data)
                    
                elif  len(sequences['DCE'])==0 and len(sequences['DWIADC'])>0:
                    
                    val_pred = net(val_image, val_meta_data)
                
                val_loss = loss(val_pred, val_label)# the order should be pred first and then label
                                                                            
                Val_loss.append(val_loss.item())
                
                val_pred = torch.sigmoid(val_pred)
                                
                Val_pred = Val_pred + list(val_pred.detach().cpu().numpy()[:,0]) 
                Val_label = Val_label + list(val_label.detach().cpu().numpy()[:,0])
        
        print('Prediction probability on validation set: ', Val_pred)
        print('length of the pred prob: ', len(Val_pred))
        print('Ground truth label on validation set: ', Val_label)
        print('length of the pred label: ',len(Val_label))
                
        Validation_loss = np.average(Val_loss)
        val_losses.append(Validation_loss)  # Append to the list
        
        # Log the validation CE loss in tensorboard
        tensorboard_writer.add_scalar("loss/val", Validation_loss, epoch)     
                
        print('Validation %s loss = %f' % (loss_name, Validation_loss))
               
        # Calculating the roc metric on validation set and AUC
        fpr, tpr, thresholds = metrics.roc_curve(np.array(Val_label), np.array(Val_pred))
        Val_auc = metrics.auc(fpr, tpr)
        tensorboard_writer.add_scalar("AUC/val", Val_auc, epoch)
        
        print("Validation AUC = {}".format(Val_auc))
        
        # Save the best model if validation loss improves
        
        if Validation_loss < best_val_loss:
            print(f"Saving the best model at epoch {epoch} with validation loss: {Validation_loss}")
            best_val_loss = Validation_loss
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_auc': best_val_auc,
                'train_losses': train_losses,  # Save loss history
                'val_losses': val_losses,  # Save loss history
            }, filename=os.path.join(model_save_path, "model_best_val_loss.pth"))
            
        if Val_auc > best_val_auc and Validation_loss < 1:
            print(f"Saving the best model at epoch {epoch} with validation auc: {Val_auc}")
            best_val_auc = Val_auc
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_auc': best_val_auc,
                'train_losses': train_losses,  # Save loss history
                'val_losses': val_losses,  # Save loss history
            }, filename=os.path.join(model_save_path, "model_best_val_auc.pth"))
        
        # Save checkpoint every 20 epochs
        if epoch % 20 == 0:
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_loss': best_val_loss,
                'best_val_auc': best_val_auc,
                'train_losses': train_losses,  # Save loss history
                'val_losses': val_losses,  # Save loss history
            }, filename=os.path.join(model_save_path, f"checkpoint_epoch_{epoch}.pth"))
            print(f'Checkpoint saved at epoch {epoch}')
            
        # Update the scheduler
        if val_metric=='loss':
        
            if isinstance(scheduler, ReduceLROnPlateau):
                
                scheduler.step(Validation_loss) 
                
            else:
                scheduler.step()
                
        elif val_metric=='auc':
            
            if isinstance(scheduler, ReduceLROnPlateau):
                
                scheduler.step(Val_auc) 
                
            else:
                scheduler.step()
                
        else:
            raise ValueError('Invalid validation metric!')
        
        print('Epoch {}, lr {}'.format(
        epoch, scheduler.get_last_lr()))
                
        
        # Plot the losses so far
        plt.plot(train_losses, label="Training Loss", color='blue')
        plt.plot(val_losses, label="Validation Loss", color='red')      
        # Plot the current point on the loss curve
        # Add legend if it's the first epoch
        if epoch == 1:
            plt.legend()
        
        # Save the figure (but do not show it)
        plt.savefig(os.path.join(model_save_path, 'progress.png'))
        
        # Close the plot to free up memory
        plt.clf()
                        
    if val_metric=='loss':
        
        net.load_state_dict(torch.load(os.path.join(model_save_path, "model_best_val_loss.pth"),map_location=device)['model_state_dict'])
        
    elif val_metric=='auc':
        
        net.load_state_dict(torch.load(os.path.join(model_save_path, "model_best_val_auc.pth"),map_location=device)['model_state_dict'])
    
    print('Finish Training')

    return  net



