import re
import json
import os
import shutil
from itertools import product

root_path = 'ROOT_PATH'

training_results_dir_name = 'pcr_classification_using_pred_seg_results'
# 'pcr_classification_using_gt_seg_results'

# output_base_dir = os.path.join(root_path, training_results_dir_name, 'Single_sequence')
# output_base_dir = os.path.join(root_path, training_results_dir_name, 'Single_sequence_multimodal')
# output_base_dir = os.path.join(root_path, training_results_dir_name, 'Multi_sequence')
output_base_dir = os.path.join(root_path, training_results_dir_name, 'Multi_sequence_modal') 

if "Multi_sequence" in output_base_dir:
    # Define the sequence combinations and networks
    DWIADC_sequences_combination = [
        ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0001', 'DWIADC_0004'],
        ['DWIADC_0002', 'DWIADC_0004'],
        ['DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0004']
    ]

    DCE_sequences_combination = [
        ['DCE_0001', 'DCE_0002'],
        ['DCE_0000', 'DCE_0001', 'DCE_0002']
    ]

    #  Multi sequence network options
    Networks = [
        'Standard_ResNet_multimodal_Pooling',
        'Standard_SwinViT_three_layer_multimodal',
        'Standard_ConvNeXt_multimodal',
        'Standard_ConvNeXt_batchnorm_multimodal'
    ]


    # Generate all combinations of DWI/ADC sequences, DCE sequences, and multi-sequence networks
    all_combinations = list(product(DWIADC_sequences_combination, DCE_sequences_combination, Networks))

elif "Single_sequence" in output_base_dir:
    # Define the sequence combinations and networks
    DWIADC_sequences_combination1 = [
        ['DWIADC_0000', 'DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0001', 'DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0002', 'DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0001', 'DWIADC_0004'],
        ['DWIADC_0002', 'DWIADC_0004'],
        ['DWIADC_0003', 'DWIADC_0004'],
        ['DWIADC_0004']
    ]

    DCE_sequences_combination1 = [[]]

    DWIADC_sequences_combination2 = [[]]
    DCE_sequences_combination2 = [
        ['DCE_0001', 'DCE_0002'],
        ['DCE_0000', 'DCE_0001', 'DCE_0002']
    ]

    #  Single sequence network options
    Networks = [
        'Standard_ResNet_singlemodal_Pooling',
        'Standard_SwinViT_three_layer_singlemodal',
        'Standard_ConvNeXt_singlemodal',
        'Standard_ConvNeXt_batchnorm_singlemodal'
    ]

    all_combinations = list(product(DWIADC_sequences_combination1, DCE_sequences_combination1, Networks)) + \
                       list(product(DWIADC_sequences_combination2, DCE_sequences_combination2, Networks))


# Ensure output directory exists
os.makedirs(output_base_dir, exist_ok=True)

# Find existing task indices
existing_tasks = [
    int(re.search(r'Task_(\d+)', folder).group(1))
    for folder in os.listdir(output_base_dir)
    if re.match(r'Task_\d+', folder)
]

# Determine the starting task index
start_idx = max(existing_tasks, default=0) + 1

# Generate JSON files in indexed folders
for i, (dwiadc_seq, dce_seq, network) in enumerate(all_combinations, start=start_idx):
    folder_name = f"Task_{i}"
    folder_path = os.path.join(output_base_dir, folder_name)
    os.makedirs(folder_path, exist_ok=True)

    json_data = {
        "network": network,
        "selected DCE sequences": dce_seq,
        "selected DWIADC sequences": dwiadc_seq
    }

    file_path = os.path.join(folder_path, "configuration.json")
    with open(file_path, 'w') as json_file:
        json.dump(json_data, json_file, indent=4)

print(f"Generated {len(all_combinations)} task folders starting from Task_{start_idx}.")