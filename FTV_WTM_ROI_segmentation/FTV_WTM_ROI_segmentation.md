After preprocessing and organizing the data into the required MedNeXt format, we used MedNeXt for FTV/WTM segmentation and ROI extraction.

## Note on local MedNeXt modification

For these experiments, we made a **small local change** to expose `max_num_epochs` as a command-line argument.

The change was applied to:

- `mednext/nnunet_mednext/run/run_training.py`
- `mednext/nnunet_mednext/training/network_training/nnUNetTrainerV2.py`

This enables passing the number of training epochs directly in the training command (e.g., `300`), instead of relying only on the trainer’s internal default.

> We do **not** include the modified MedNeXt source code in this repository. This note is provided for reproducibility.

## FTV Segmentation

### Training command

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task003_breastDCE ${INDEX} 300 -p nnUNetPlansv2.1_trgSp_1x1x1
```

### Argument description

- `3d_fullres`  
  nnU-Net configuration (`3d_fullres` pipeline).

- `nnUNetTrainerV2_MedNeXt_S_kernel3`  
  Trainer class (MedNeXt small variant, kernel size 3).

- `Task003_breastDCE`  
  Dataset/task identifier.

- `${INDEX}`  
  Fold index for 5-fold cross-validation.  
  Valid values: `0 1 2 3 4`.

- `300`  
  Custom argument (local modification) used to set `max_num_epochs=300`.

- `-p nnUNetPlansv2.1_trgSp_1x1x1`  
  Plan identifier used for preprocessing/training configuration.

### Validation command

Validation was run to generate out-of-fold predictions and probability maps.

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task003_breastDCE ${INDEX} 300 -val -p nnUNetPlansv2.1_trgSp_1x1x1 --npz
```
 `${INDEX}` is the fold index for 5-fold cross-validation (`0 1 2 3 4`).

### Testing command

```bash
mednextv1_predict \
  -i ${FOLDER_WITH_TEST_CASES} \
  -o ${PREDICTION_OUTPUT_FOLDER} \
  -tr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -ctr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -m 3d_fullres \
  -p nnUNetPlansv2.1_trgSp_1x1x1 \
  -t Task003_breastDCE \
  --save_npz
```
# WTM segmentation

### Training command

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task006_breastDWIADCFTV ${INDEX} 300 -p nnUNetPlansv2.1_trgSp_1x1x1
```

### Validation command

Validation was run to generate out-of-fold predictions and probability maps.

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task006_breastDWIADCFTV ${INDEX} 300 -val -p nnUNetPlansv2.1_trgSp_1x1x1 --npz
```
 `${INDEX}` is the fold index for 5-fold cross-validation (`0 1 2 3 4`).

### Testing command

```bash
mednextv1_predict \
  -i ${FOLDER_WITH_TEST_CASES} \
  -o ${PREDICTION_OUTPUT_FOLDER} \
  -tr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -ctr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -m 3d_fullres \
  -p nnUNetPlansv2.1_trgSp_1x1x1 \
  -t Task006_breastDWIADCFTV \
  --save_npz
```

# ROI segmentation

### Training command

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task009_breastDCEFTVWTMROI ${INDEX} 300 -p nnUNetPlansv2.1_trgSp_1x1x1
```

### Validation command

Validation was run to generate out-of-fold predictions and probability maps.

```bash
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_S_kernel3 Task009_breastDCEFTVWTMROI ${INDEX} 300 -val -p nnUNetPlansv2.1_trgSp_1x1x1 --npz
```
 `${INDEX}` is the fold index for 5-fold cross-validation (`0 1 2 3 4`).

### Testing command

```bash
mednextv1_predict \
  -i ${FOLDER_WITH_TEST_CASES} \
  -o ${PREDICTION_OUTPUT_FOLDER} \
  -tr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -ctr nnUNetTrainerV2_MedNeXt_S_kernel3 \
  -m 3d_fullres \
  -p nnUNetPlansv2.1_trgSp_1x1x1 \
  -t Task009_breastDCEFTVWTMROI \
  --save_npz
```


## Sweeping segmentation outputs

- Use `sweep_cv.py` to collect out-of-fold prediction masks and probability maps into `cv_niftis_raw_all` for:
  - `Task003_breastDCE`
  - `Task006_breastDWIADCFTV`

- Use `convert_segmentation_probability_map.py` to reconstruct probability maps to the original image/mask size.  
  (Raw probability maps are stored as cropped `.npz` files and should be reconstructed using the corresponding `.pkl` files.)

For the training set, both `Task003_breastDCE` and `Task006_breastDWIADCFTV` should contain:

```text
cv_niftis_raw/      # out-of-fold predicted binary segmentation masks
val_sweep_probmap/  # out-of-fold reconstructed probability maps
```
