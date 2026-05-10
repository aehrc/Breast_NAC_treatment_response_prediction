# Raw Data Preprocessing

## 1. Convert DICOM to NIfTI

Use `dcm2niix` to convert DICOM images to NIfTI format.

## 2. Reorient DCE Volumes

Use SimpleITK to reorient bilateral DCE volumes into RAS orientation:

```python
sitk.DICOMOrient(DCE_volume, "RAS")
```

Save the reoriented DCE volumes into the `DCE_whole` folder as:

```text
DCE_0.nii.gz
DCE_1.nii.gz
...
DCE_n.nii.gz
```

## 3. Extract Acquisition Time

Extract the acquisition time for DCE DICOM and save it into:

```text
DCE_temporal_infor.json
```
Acquisition times should correspond to the ordered DCE sequence.

Save this file in each case folder using the following format:

```json
{
  "Case name": "XXXXX",
  "Time folder": "XXXXXT0XXXX", # treatment time point, here we only use T0
  "Acquisition time": [
    "091630",
    "091816",
    "091953",
    "092130",
    "092308",
    "092445",
    "092649"
  ]
}
```

## 4. Resample DCE Analysis Mask 

Resample the DCE analysis mask onto the bilateral DCE image space.

Save the resampled mask into the folder:

```text
Analysis Mask whole/
```

with the filename:

```text
mask.nii.gz
```

## 5. Resample DWI, ADC Maps, and WTM Mask

Resample the following images onto the DCE image space:

- DWI images
- ADC maps
- WTM mask

Save the resampled DWI images into:

```text
DWI_whole_resampled/
```

using the filenames:

```text
DWI_b0.nii.gz
DWI_b100.nii.gz
DWI_b600.nii.gz
DWI_b800.nii.gz
```
Save the resampled ADC images into:

```text
ADC_whole_resampled/
```
using the filenames:

```text
ADC.nii.gz
```

Save the resampled WTM mask into:

```text
DWI_whole_MASK_resampled/
```

using the filename:

```text
mask.nii.gz
```

## Preprocessed Data Structure

After preprocessing, the data structure should be:

```text
Train_reorient/
└── case_name/
    └── treatment_time_point_folder/
        ├── DCE_whole/
        │   ├── DCE_0/
        │   │   └── DCE_0.nii.gz
        │   ├── DCE_1/
        │   │   └── DCE_1.nii.gz
        │   ├── ...
        │   └── DCE_n/
        │       └── DCE_n.nii.gz
        │
        ├── DCE_temporal_infor.json
        │
        ├── Analysis Mask whole/
        │   └── mask.nii.gz
        │
        ├── DWI_whole_resampled/
        │   ├── DWI_b0.nii.gz
        │   ├── DWI_b100.nii.gz
        │   ├── DWI_b600.nii.gz
        │   └── DWI_b800.nii.gz
        │
        ├── ADC_whole_resampled/
        │   └── ADC.nii.gz
        │
        └── DWI_whole_MASK_resampled/
            └── mask.nii.gz
```

# Data Preparation for Segmentation and ROI prediction Model

## 1. Prepare DCE Data for FTV segmentation

Sample DCE images at **0 s**, **150 s**, and **450 s** using function "sample_and_save_DCE_data_in_nnunet_format_3volumes" in utils.py 

```python
sample_times = [0.0, 150.0, 450.0]

sample_and_save_DCE_data_in_nnunet_format_3volumes(
    case_path,
    case_names,
    image_save_path,
    mask_save_path,
    time_point="T0",
    sample_times=sample_times,
    which_mask="FTV"
)
```

The input arguments are:

```text
case_path:
    root_path/Train_reorient/
    or
    root_path/Test_reorient/

case_names:
    A list of case names.

image_save_path:
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/imagesTr/ for training
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/imagesTs/ for testing

mask_save_path:
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/labelsTr/ for training
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task003_breastDCE/labelsTs/ for testing
```

The generated DCE dataset should follow the nnU-Net format:

```text
dataset/nnUNet_raw_data_base/
        └── nnUNet_raw_data/
            └── Task003_breastDCE/
                ├── imagesTr/
                │   ├── breastDCE_000_0000.nii.gz
                │   ├── breastDCE_000_0001.nii.gz
                │   └── breastDCE_000_0002.nii.gz
                │
                └── labelsTr/
                    └── breastDCE_000.nii.gz
```

The DCE image channels are:

```text
breastDCE_000_0000.nii.gz   # DCE at 0 s
breastDCE_000_0001.nii.gz   # DCE subtraction image sampled at 150 s
breastDCE_000_0002.nii.gz   # DCE subtraction image sampled at 450 s
```

The DCE label is:

```text
breastDCE_000.nii.gz        # FTV mask label
```

## 2. Prepare DWI and ADC Data for WTM segmentation

Save DWI and ADC images in nnU-Net format using function "sample_and_save_DWIADC_data_in_nnunet_format" in in preprocessing/utils.py.

```python
sample_and_save_DWIADC_data_in_nnunet_format(
    case_path,
    case_names,
    image_save_path,
    mask_save_path,
    time_point="T0"
)
```

The input arguments are:

```text
case_path:
    root_path/Train_reorient/
    or
    root_path/Test_reorient/

case_names:
    A list of case names.

image_save_path:
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/imagesTr/ for training
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/imagesTs/ for testing

mask_save_path:
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/labelsTr/ for training
    dataset/nnUNet_raw_data_base/nnUNet_raw_data/Task006_breastDWIADCFTV/labelsTs/ for testing
```

The generated DWI/ADC dataset should follow the nnU-Net format:

```text
dataset/nnUNet_raw_data_base/
        └── nnUNet_raw_data/
            └── Task006_breastDWIADCFTV/
                ├── imagesTr/
                │   ├── breastDWIADC_000_0000.nii.gz
                │   ├── breastDWIADC_000_0001.nii.gz
                │   ├── breastDWIADC_000_0002.nii.gz
                │   ├── breastDWIADC_000_0003.nii.gz
                │   └── breastDWIADC_000_0004.nii.gz
                │
                └── labelsTr/
                    └── breastDWIADC_000.nii.gz
```

The DWI/ADC image channels are:

```text
breastDWIADC_000_0000.nii.gz   # DWI b=0
breastDWIADC_000_0001.nii.gz   # DWI b=100
breastDWIADC_000_0002.nii.gz   # DWI b=600
breastDWIADC_000_0003.nii.gz   # DWI b=800
breastDWIADC_000_0004.nii.gz   # ADC
```

The DWI/ADC label is:

```text
breastDWIADC_000.nii.gz        # DWI whole-tumour mask label
```


For the WTM segmentation model, the predicted FTV probability map from the DCE segmentation task is injected as the final image channel.

The prepared dataset should follow this structure:

```text
dataset/
└── nnUNet_raw_data_base/
    └── nnUNet_raw_data/
        └── Task006_breastDWIADCFTV/
            ├── imagesTs/
            │   ├── breastDWIADC_000_0000.nii.gz
            │   ├── breastDWIADC_000_0001.nii.gz
            │   ├── breastDWIADC_000_0002.nii.gz
            │   ├── breastDWIADC_000_0003.nii.gz
            │   ├── breastDWIADC_000_0004.nii.gz
            │   └── breastDWIADC_000_0005.nii.gz
            │
            └── labelsTr/
                └── breastDWIADC_000.nii.gz
```

The DWI/ADC/FTV image channels are:

```text
breastDWIADC_000_0000.nii.gz   # DWI b=0
breastDWIADC_000_0001.nii.gz   # DWI b=100
breastDWIADC_000_0002.nii.gz   # DWI b=600
breastDWIADC_000_0003.nii.gz   # DWI b=800
breastDWIADC_000_0004.nii.gz   # ADC
breastDWIADC_000_0005.nii.gz   # Predicted FTV probability map
```

The label file is:

```text
breastDWIADC_000.nii.gz        # DWI whole-tumour mask label
```

## 3. Prepare Data for rectangle ROI segmentation

The DCE volumes used in FTV segmentation, the predicted probability map for FTV and WTM segmentations are used for ROI segmentation. The prepared dataset should follow this structure:

```text
nnUNet_raw_data_base/
└── nnUNet_raw_data/
    └── Task009_breastDCEFTVWTMROI/
        ├── imagesTr/
        │   ├── breastDCE_000_0000.nii.gz
        │   ├── breastDCE_000_0001.nii.gz
        │   └── breastDCE_000_0002.nii.gz
        |   ├── breastDCE_000_0003.nii.gz #FTV predicted probability map
        │   └── breastDCE_000_0004.nii.gz #WTM predicted probability map
        │
        └── labelsTr/
            └── breastDCE_000.nii.gz # Analysis Mask<32
```
