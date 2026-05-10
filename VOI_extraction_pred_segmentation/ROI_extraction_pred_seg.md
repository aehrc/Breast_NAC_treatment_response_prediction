## Prediction-Based ROI Extraction for the Fully Automatic Pipeline

This pipeline uses previously predicted **FTV**, **WTM**, and **ROI (VOI)** masks to extract breast ROIs for pCR classification.

ROI selection is further refined using probability maps from FTV and WTM predictions.

### Scripts

- **`Analyse_ROI_FTV_WTM.py`**  
  Analyzes and reports FTV/WTM probabilities within each ROI.  
  Probability thresholds are empirically selected from out-of-fold cross-validation predictions.

- **`ROI_selection.py`**  
  Selects and saves VOIs that satisfy the probability thresholds.

- **`Extract_ROI_using_seg.py`**  
  Extracts ROIs from DCE/DWI images and corresponding segmentation masks.  
  In the test phase, ground truth is used only to separate ROIs into TP/FP folders for evaluation.  
  TP and FP ROIs are treated the same in downstream pCR prediction.

  > **Note:** This script includes evaluation-specific TP/FP grouping for test data.  
  > For a pure inference-only workflow (no ground-truth usage), please adapt the script to disable TP/FP assignment and assign uniform names all predicted ROIs.

- **`MRLD_generation_pred_seg.py`**  
  Computes MRLD from predicted tumor masks (fully automatic setting).

- **`Generate_dilated_masks_pred_seg.py`**  
  Dilates tumor masks using a spherical kernel (radius = 5 mm).

## Output Dataset Structure (for pCR Classification)

```text
dataset_for_classification_pred_seg/
└── breast_000/
    ├── DCE_000.nii.gz
    ├── DCE_001.nii.gz
    ├── DCE_002.nii.gz
    ├── DCE_seg.nii.gz
    ├── DCE_seg_Dilated.nii.gz
    ├── DWIADC_0000.nii.gz
    ├── DWIADC_0001.nii.gz
    ├── DWIADC_0002.nii.gz
    ├── DWIADC_0003.nii.gz
    ├── DWIADC_0004.nii.gz
    ├── DWIADC_seg.nii.gz
    └── DWIADC_seg_Dilated.nii.gz
```