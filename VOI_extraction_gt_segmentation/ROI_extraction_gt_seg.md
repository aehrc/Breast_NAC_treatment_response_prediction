## Semi-automatic pipeline (GT-based ROI extraction)

In the semi-automatic pipeline, ground-truth FTV, WTM and ROI(VOI) masks are used to extract breast ROIs for pCR classification.

- Run `Extract_breast_ROI_using_gt_seg` to extract ROIs containing the tumor.
- Run `Generate_dilated_masks_gt_seg.py` to dilate the tumor masks using a spherical kernel with a 5 mm radius.

## Output dataset structure (for pCR classification)

```text
dataset_for_classification_gt_seg/
└── breast_000/
    ├── DCE_000.nii.gz
    ├── DCE_001.nii.gz
    ├── DCE_002.nii.gz
    ├── DCE_gt.nii.gz
    ├── DCE_gt_Dilated.nii.gz
    ├── DWIADC_0000.nii.gz
    ├── DWIADC_0001.nii.gz
    ├── DWIADC_0002.nii.gz
    ├── DWIADC_0003.nii.gz
    ├── DWIADC_0004.nii.gz
    ├── DWIADC_gt.nii.gz
    └── DWIADC_gt_Dilated.nii.gz