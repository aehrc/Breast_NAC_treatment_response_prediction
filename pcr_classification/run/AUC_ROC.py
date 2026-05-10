import os
import sys
# Add the parent directory to the Python path
current_folder = os.path.dirname(os.path.abspath(__file__))
parent_folder_path = os.path.abspath(os.path.join(current_folder, '..'))
sys.path.append(parent_folder_path)
import argparse
import pandas as pd
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import numpy as np
from natsort import natsorted
import json

def calculate_sen_spe_tpr_fpr(predict, true_cate):
    predict = np.asarray(predict).astype(int)
    true_cate = np.asarray(true_cate).astype(int)

    TP = np.sum((predict == 1) & (true_cate == 1))
    TN = np.sum((predict == 0) & (true_cate == 0))
    FP = np.sum((predict == 1) & (true_cate == 0))
    FN = np.sum((predict == 0) & (true_cate == 1))

    # Avoid division by zero
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    tpr = sensitivity
    fpr = FP / (FP + TN) if (FP + TN) > 0 else 0

    return sensitivity, specificity, tpr, fpr, accuracy


def weights_val_auc (val_aucs):
    weights = val_aucs / np.sum(val_aucs)
    return weights

def find_threshold(tpr, fpr, thresholds):
    
    # Calculate the area under the ROC curve (AUC) for reference
    # roc_auc = auc(fpr, tpr)
    
    # Find the optimal threshold (looking for the highest TPR with the lowest FPR)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    optimal_fpr = fpr[optimal_idx]
    return optimal_threshold, optimal_tpr, optimal_fpr

def find_threshold_minimum_distance (tprs, fprs, thresholds, tpr_threshold = -1):
    # minimum distance
    
    if tpr_threshold <= 0:
        metric = np.sqrt((1-tprs)**2 + fprs**2)
        # index = np.argmin(metric)
        min_value = np.min(metric)  # Find the minimum value in the metric array
        min_indices = np.where(metric == min_value)[0]  # Find all indices where the metric equals the minimum value
        if len(min_indices) % 2 == 0:  # Check if the number of elements is even
            middle_index = min_indices[(len(min_indices) // 2) - 1]  # Use the lower middle index
        else:
            middle_index = min_indices[len(min_indices) // 2]
        
        # return thresholds[middle_index], tprs[middle_index], fprs[middle_index], min_value   
        return thresholds[min_indices[0]], tprs[min_indices[0]], fprs[min_indices[0]], min_value  
        # return thresholds[min_indices[-1]], tprs[min_indices[-1]], fprs[min_indices[-1]], min_value  
    
    else:
        
        tpr_ = tprs[tprs>=tpr_threshold]
        fpr_ = fprs[tprs>=tpr_threshold]
        threshold_ = thresholds[tprs>=tpr_threshold]
        metric = np.sqrt((1-tpr_)**2 + fpr_**2)
        index = np.argmin(metric)
        min_value = np.min(metric)  # Find the minimum value in the metric array
        
        return threshold_[index], tpr_[index], fpr_[index], min_value
    
def majority_voting (all_preds, thresholds):
    '''
    all_preds: list of predictions from each fold (5 lists in on list)
    thresholds: list of thresholds from each fold
    '''
    all_binary_preds = []
    for i in range(len(thresholds)):
        all_binary_preds.append([1 if pred >= thresholds[i] else 0 for pred in all_preds[i]])

    all_binary_preds = np.array(all_binary_preds)
    majority_voting_pred = np.average(all_binary_preds, axis=0) >= 0.5
    return majority_voting_pred

def aggregate_pred_test_predictions_to_case_level(prediction_df, case_meta_df):
    """
    Collapse ROI-level predicted-segmentation test predictions to one probability per case.
    We use the average ROI probability for each case because, at test time, the true tumour
    ROI is unknown among TP/FP candidate ROIs.
    """
    if 'Formatted Index' not in prediction_df.columns or 'Pred prob' not in prediction_df.columns:
        raise KeyError("Prediction dataframe must contain 'Formatted Index' and 'Pred prob' columns.")

    prediction_df = prediction_df.copy()
    prediction_df['Formatted Index'] = prediction_df['Formatted Index'].astype(int)
    prediction_df['Pred prob'] = prediction_df['Pred prob'].astype(float)

    
    case_prob_map = prediction_df.groupby('Formatted Index')['Pred prob'].mean().to_dict()


    case_level_ids = []
    case_level_gt = []
    case_level_probs = []

    for _, row in case_meta_df.iterrows():
        case_id = int(row['Formatted Index'])
        if case_id not in case_prob_map:
            continue
        case_level_ids.append(case_id)
        case_level_gt.append(int(row['pcr']))
        case_level_probs.append(float(case_prob_map[case_id]))

    return case_level_ids, case_level_gt, case_level_probs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_or_pred', help='using gt segmentation or predicted segmentation', type=str, default="gt")
    parser.add_argument('--Sequence_mode', help = 'Multi or single sequence', default='Multi_sequence_modal')
    parser.add_argument('--which_chk', help = 'using the best loss or auc checkpoints', default='auc')

    args = parser.parse_args()   
    root_path = 'ROOT_PATH'
    
    plt.close('all')
    Network_tasks = []
    Selected_DCE_sequences_tasks = []
    Selected_DWIADC_sequences_tasks = []
    all_task_test_ensemble_AUC = []
    all_task_test_mean_AUC = []
    all_task_test_std_AUC = []
    
    all_task_val_mean_AUC = []
    all_task_val_std_AUC = []
    all_task_val_ensemble_AUC = []

    all_task_test_sensitivity_voting = []
    all_task_test_specificity_voting = []
    all_task_test_accuracy_voting = []
    all_task_test_dist_metric_voting = []

    all_task_test_sensitivity_ensemble = []
    all_task_test_specificity_ensemble = []
    all_task_test_accuracy_ensemble = []
    all_task_test_dist_metric_ensemble = []

    all_if_include_clinical_data = []
    
    # test meta data
    test_meta_df_path = os.path.join(root_path,'pcr_classification_split','test_cases_pcr.xlsx')
    test_meta_df = pd.read_excel(test_meta_df_path, sheet_name='test')
    test_gt = test_meta_df['pcr'].tolist()
    # validation meta data
    train_meta_df_path = os.path.join(root_path,'pcr_classification_split','cross_validation_splits_pcr.xlsx')
      
    if args.gt_or_pred=='pred':
        Tasks_path = os.path.join(root_path, 'pcr_classification_using_pred_seg_results', args.Sequence_mode)
      
    elif args.gt_or_pred=='gt':
        Tasks_path = os.path.join(root_path, 'pcr_classification_using_gt_seg_results', args.Sequence_mode)
    # get all task names
    Tasks = natsorted(os.listdir(Tasks_path))
    Tasks = natsorted([task for task in os.listdir(Tasks_path) if "Task" in task])
    
    Processed_Tasks = []

    for i, task in enumerate(Tasks):
        
        task_path =  os.path.join(Tasks_path, task)
        prediction_folder = os.path.join(task_path, 'prediction')
        
        if args.gt_or_pred=='pred':
            test_prediction_path = os.path.join(task_path, 'prediction','Prediction_model_best_val_' + args.which_chk +'_' + args.gt_or_pred +'_correct.xlsx')
            roc_curve_path = os.path.join(prediction_folder, f'ROC_Curve_{task}_'+ args.which_chk + '_correct.png') 
        elif args.gt_or_pred=='gt':
            test_prediction_path = os.path.join(task_path, 'prediction','Prediction_model_best_val_' + args.which_chk +'_' + args.gt_or_pred +'.xlsx')
            roc_curve_path = os.path.join(prediction_folder, f'ROC_Curve_{task}_'+ args.which_chk + '.png') 

        val_prediction_path = os.path.join(task_path, 'validation','Prediction_model_best_val_' + args.which_chk +'_' + args.gt_or_pred +'.xlsx')
        
        if os.path.exists(test_prediction_path) and os.path.exists(val_prediction_path):
            print(f"Files exist: {test_prediction_path}, {val_prediction_path}")
        else:
            print(f"Missing file(s): {test_prediction_path}, {val_prediction_path}")
            continue
            
        config_path = os.path.join(task_path, 'configuration.json')
        with open(config_path, "r") as file:
            config = json.load(file)  # Converts JSON into a Python dictionary
        
        Processed_Tasks.append(task)
        Network_tasks.append(config["network"])
        # Initialize a plot for ROC curves of each fold
        plt.figure(figsize=(8, 8))
        all_val_AUCs = []
        all_test_AUCs = []
        test_avg_prob = []
        all_val_gt = []
        all_val_pred = []
        all_thresholds_voting = []
        all_test_prob = []
        # Loop over each fold and calculate ROC, AUC
        for fold in range(5):
            # calculate validation AUC
            if ('Val' + str(fold)) in pd.ExcelFile(val_prediction_path).sheet_names:
                val_pred_df = pd.read_excel(val_prediction_path, 'Val' + str(fold))
                val_meta_df = pd.read_excel(train_meta_df_path, 'Val' + str(fold))

                if args.Sequence_mode == 'Single_sequence_multimodal' or args.Sequence_mode == 'Multi_sequence_modal':
                    # when using clinical data in addition to MRI data, if the 'SBRgrade' is 3 (NA), then exclude the instance
                    val_meta_df = val_meta_df[val_meta_df['SBRgrade'] != 3].copy()

                if val_meta_df['Formatted Index'].astype(int).tolist() != val_pred_df['Formatted Index'].astype(int).tolist():
                    raise ValueError(
                        f"Formatted Index mismatch at {task} fold {fold}: "
                        f"val_gt indices={val_meta_df['Formatted Index'].astype(int).tolist()}, "
                        f"val_prediction indices={val_pred_df['Formatted Index'].astype(int).tolist()}"
                    )

                val_prediction = val_pred_df['Pred prob'].tolist()
                val_gt = val_meta_df['pcr'].tolist()

                if len(val_gt) != len(val_prediction):
                    raise ValueError(
                        f"Length mismatch at {task} fold {fold}: "
                        f"len(val_gt)={len(val_gt)}, "
                        f"len(val_prediction)={len(val_prediction)}"
                    )


                all_val_gt.append(val_gt)
                all_val_pred.append(val_prediction)
                # Calculate ROC curve and AUC for the current fold
                val_fpr, val_tpr, val_thresholds = roc_curve(val_gt, val_prediction)
                val_roc_auc = auc(val_fpr, val_tpr)
                all_val_AUCs.append(val_roc_auc)
                # get thresholds for majority voting
                threshold, tpr, fpr, min_value = find_threshold_minimum_distance (val_tpr, val_fpr, val_thresholds)
                all_thresholds_voting.append(threshold)
                
                # Plot ROC curve for the current fold
                # plt.plot(fpr, tpr, lw=2, linestyle='--', label=f'Fold {fold} (AUC = {roc_auc:.2f})')
            # calculate test AUC
            if ('Test' + str(fold)) in pd.ExcelFile(test_prediction_path).sheet_names:
                # Read predictions for the current fold
                test_prediction_df = pd.read_excel(test_prediction_path, 'Test' + str(fold))

                if args.gt_or_pred == 'pred':
                    case_level_ids, fold_test_gt, test_prediction = aggregate_pred_test_predictions_to_case_level(test_prediction_df, test_meta_df)
                    matched_test_meta_df = test_meta_df[
                        test_meta_df['Formatted Index'].astype(int).isin(case_level_ids)
                    ].copy()

                    matched_test_meta_df['Formatted Index'] = matched_test_meta_df['Formatted Index'].astype(int)
                    matched_test_meta_df = matched_test_meta_df.set_index('Formatted Index').loc[case_level_ids].reset_index()

                    if matched_test_meta_df['Formatted Index'].tolist() != case_level_ids:
                        raise ValueError(
                            f"Test case ID mismatch at {task} fold {fold}: "
                            f"aggregated case ids={case_level_ids}, "
                            f"test_meta_df case ids={matched_test_meta_df['Formatted Index'].tolist()}"
                        )

                    if matched_test_meta_df['pcr'].astype(int).tolist() != fold_test_gt:
                        raise ValueError(
                            f"Test pcr mismatch at {task} fold {fold}: "
                            f"aggregated case_level_gt={fold_test_gt}, "
                            f"test_meta_df pcr={matched_test_meta_df['pcr'].astype(int).tolist()}"
                        )
        
                else:
                    fold_test_gt = test_gt
                    test_prediction = test_prediction_df['Pred prob'].tolist()

                if len(fold_test_gt) != len(test_prediction):
                    raise ValueError(
                        f"Test length mismatch at {task} fold {fold}: "
                        f"len(test_gt)={len(fold_test_gt)}, "
                        f"len(test_prediction)={len(test_prediction)}"
                    )

                all_test_prob.append(test_prediction)
                # Calculate ROC curve and AUC for the current fold
                
                test_fpr, test_tpr, _ = roc_curve(fold_test_gt, test_prediction)
                test_roc_auc = auc(test_fpr, test_tpr)
                all_test_AUCs.append(test_roc_auc)
                
                # Plot ROC curve for the current fold
                plt.plot(test_fpr, test_tpr, lw=2, linestyle='--', label=f'Fold {fold} (AUC = {test_roc_auc:.3f})')
        
        if len(all_test_prob) == 0:
            print(f"Skipping {task} as no valid folds were processed.")
            # Pop the incorrectly appended values from lists
            Processed_Tasks.pop()
            Network_tasks.pop()
            plt.close()
            continue
            
        # Calculate mean and standard deviation of test AUC
        test_mean_auc = np.mean(all_test_AUCs)
        all_task_test_mean_AUC.append(test_mean_auc)
        test_std_auc = np.std(all_test_AUCs)
        all_task_test_std_AUC.append(test_std_auc)

        all_task_val_mean_AUC.append(np.mean(all_val_AUCs))
        all_task_val_std_AUC.append(np.std(all_val_AUCs))
        
        # Plot a diagonal line for reference
        plt.plot([0, 1], [0, 1], color='grey', linestyle='--')
              
        if args.gt_or_pred == 'pred':
            eval_test_gt = fold_test_gt
        else:
            eval_test_gt = test_gt

        test_avg_prob = np.mean(all_test_prob.copy(), axis=0)
        test_avg_fpr, test_avg_tpr, _ = roc_curve(eval_test_gt, test_avg_prob)
        test_avg_roc_auc = auc(test_avg_fpr, test_avg_tpr)
        all_task_test_ensemble_AUC.append(test_avg_roc_auc)
                
        Selected_DCE_sequences_tasks.append(config["selected DCE sequences"])
        Selected_DWIADC_sequences_tasks.append(config["selected DWIADC sequences"])
        # Plot the average ROC curve
        plt.plot(test_avg_fpr, test_avg_tpr, color='black', lw=3, linestyle='-', 
                 label=f'Average (AUC = {test_avg_roc_auc:.2f})')
        
        # Configure the plot
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'Receiver Operating Characteristic (ROC) Curve per Fold\nMean AUC = {test_mean_auc:.2f} ± {test_std_auc:.2f}, Average AUC = {test_avg_roc_auc:.2f}')
        plt.legend(loc="lower right")
    
        # Make the plot square
        plt.gca().set_aspect('equal', adjustable='box')
        plt.grid(True)
        # Show the plot
        # plt.show()
        
        # Save the ROC curve image in the prediction folder
        plt.savefig(roc_curve_path, dpi=300, bbox_inches='tight')
        print(f"📊 ROC Curve saved: {roc_curve_path}")
        
        plt.close()  # Close the figure to free memory

        '''
        Get the majority voting prediction on test set
        '''
        majority_voting_pred = majority_voting(all_test_prob, all_thresholds_voting)
        sensitivity_voting, specificity_voting, tpr_voting, fpr_voting, acc_voting = calculate_sen_spe_tpr_fpr(majority_voting_pred, eval_test_gt)
        dist_metric_voting = np.sqrt((1-tpr_voting)**2 + fpr_voting**2)
        all_task_test_sensitivity_voting.append(sensitivity_voting)
        all_task_test_specificity_voting.append(specificity_voting)
        all_task_test_accuracy_voting.append(acc_voting)
        all_task_test_dist_metric_voting.append(dist_metric_voting)
        
        '''
        Get the prediction based on ensemble validation predictions (combining all cv predictions of validation cases)

        '''
        flatten_val_gt = [item for sublist in all_val_gt for item in sublist]
        flatten_val_pred = [item for sublist in all_val_pred for item in sublist]
        val_fpr, val_tpr, val_thresholds = roc_curve(flatten_val_gt, flatten_val_pred)

        all_task_val_ensemble_AUC.append(auc(val_fpr, val_tpr))

        threshold, tpr, fpr, min_value = find_threshold_minimum_distance (val_tpr, val_fpr, val_thresholds)
        ensemble_test_pred = [1 if pred >= threshold else 0 for pred in test_avg_prob]
        sensitivity_ensemble, specificity_ensemble, tpr_ensemble, fpr_ensemble, acc_ensemble = calculate_sen_spe_tpr_fpr(ensemble_test_pred, eval_test_gt)
        all_task_test_sensitivity_ensemble.append(sensitivity_ensemble)
        all_task_test_specificity_ensemble.append(specificity_ensemble)
        all_task_test_accuracy_ensemble.append(acc_ensemble)
        all_task_test_dist_metric_ensemble.append(np.sqrt((1-tpr_ensemble)**2 + fpr_ensemble**2))

        if args.Sequence_mode == 'Single_sequence_multimodal' or args.Sequence_mode == 'Multi_sequence_modal':
            all_if_include_clinical_data.append(1)
        else:
            all_if_include_clinical_data.append(0)


        
    models_AUC = {'Task': Processed_Tasks,
                  'Network': Network_tasks,
                  'Selected DCE sequences': Selected_DCE_sequences_tasks,
                  'Selected DWIADC sequences': Selected_DWIADC_sequences_tasks,
                  'If include clinical data': all_if_include_clinical_data,
                  'Testing Ensemble AUC': all_task_test_ensemble_AUC,
                  'Testing Mean AUC': all_task_test_mean_AUC,
                  'Testing Standard deviation AUC': all_task_test_std_AUC,
                  'Validation Ensemble AUC': all_task_val_ensemble_AUC,
                  'Validation Mean AUC': all_task_val_mean_AUC,
                  'Validation Standard deviation AUC': all_task_val_std_AUC,
                  'Majority Voting Sensitivity': all_task_test_sensitivity_voting,
                  'Majority Voting Specificity': all_task_test_specificity_voting,
                  'Majority Voting Accuracy': all_task_test_accuracy_voting,
                  'Majority Voting Distance to the optimal point': all_task_test_dist_metric_voting,
                  
                  'Ensemble Sensitivity': all_task_test_sensitivity_ensemble,
                  'Ensemble Specificity': all_task_test_specificity_ensemble,
                  'Ensemble Accuracy': all_task_test_accuracy_ensemble,
                  'Ensemble distance to the optimal point': all_task_test_dist_metric_ensemble,
                    
                  }
    
    # Convert to DataFrame
    df = pd.DataFrame(models_AUC)

    # Check and remove duplicates before ranking
    duplicate_key_cols = [
        'Network',
        'Selected DCE sequences',
        'Selected DWIADC sequences',
        'If include clinical data'
    ]

    if all(col in df.columns for col in duplicate_key_cols):
        # Convert potential list/dict values in key columns to hashable values for duplicated()
        key_df = df[duplicate_key_cols].copy()

        def _to_hashable(value):
            if isinstance(value, list):
                return tuple(_to_hashable(v) for v in value)
            if isinstance(value, dict):
                return tuple(sorted((k, _to_hashable(v)) for k, v in value.items()))
            if isinstance(value, np.ndarray):
                return tuple(_to_hashable(v) for v in value.tolist())
            return value

        if hasattr(key_df, 'map'):
            key_df = key_df.map(_to_hashable)
        else:
            key_df = key_df.applymap(_to_hashable)

        duplicate_mask = key_df.duplicated(keep=False)
        duplicate_count = int(duplicate_mask.sum())
        if duplicate_count > 0:
            print(f"Found {duplicate_count} duplicate rows based on {duplicate_key_cols}.")
            # Keep the first occurrence of each duplicated configuration
            before_count = len(df)
            keep_mask = ~key_df.duplicated(keep='first')
            df = df.loc[keep_mask].reset_index(drop=True)
            print(f"Removed {before_count - len(df)} duplicate rows before ranking.")
    else:
        print(f"Duplicate check skipped: missing one or more key columns: {duplicate_key_cols}")
    
    # Sort by AUC in descending order (highest AUC first)
    df_sorted = df.sort_values(by='Testing Ensemble AUC', ascending=False)
    excel_path = os.path.join(Tasks_path, "test_performance_all_models_"+ args.Sequence_mode + '_'+ args.gt_or_pred + '_' + args.which_chk + '_recalculated'+ ".xlsx")
    df_sorted.to_excel(excel_path, index=False)
    # Display the ranked models
    print(df_sorted)
    
    
