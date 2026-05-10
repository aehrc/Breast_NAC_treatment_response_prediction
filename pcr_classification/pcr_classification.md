## Construct training configuration files

Use `pcr_classification/run/Generate_training_combination_config.py` to generate training configuration files for all tasks.

Task modes:
- **Single_sequence**: use only DCE **or** DWI/ADC sequences
- **Single_sequence_multimodal**: use only DCE **or** DWI/ADC sequences + clinical (metadata) variables
- **Multi_sequence**: use both DCE **and** DWI/ADC sequences
- **Multi_sequence_modal**: use both DCE **and** DWI/ADC sequences + clinical (metadata) variables

---

## Training

Training is run with 5-fold cross-validation.  
Data splits are defined in:

`pcr_classification_split/cross_validation_splits_pcr.xlsx`

### 1) Image-only training (`train.py`)

Use `run/train.py` for image-sequence tasks (single-sequence or multi-sequence):

```bash
python train.py \
  --Task_index $TASK_ID \
  --Sequence_mode Single_sequence \  # Single_sequence or Multi_sequence
  --fold $FOLD_ID \                  # 0-4
  --gt_or_pred gt \                  # gt or pred
  --num_epoch 100 \
  --batch 6 \
  --num_classes 1 \
  --aug 5 \
  --lr 1e-3 \
  --loss_name BCE_loss \
  --scheduler_type customized_exponential \
  --val_metirc auc \
  --if_dropout \
  --if_maskout
```

### 2) Multimodal training (`train_multimodal.py`)

Use `run/train_multimodal.py` for tasks that combine image sequences (single- or multi-sequence) with clinical variables:

```bash
python train_multimodal.py \
  --Task_index $TASK_ID \
  --Sequence_mode Single_sequence_multimodal \  # Single_sequence_multimodal or Multi_sequence_modal
  --fold $FOLD_ID \                             # 0-4
  --gt_or_pred gt \                             # gt or pred
  --metadata_to_extract age Ltype hrher4g SBRgrade MRLD \
  --num_epoch 100 \
  --batch 6 \
  --num_classes 1 \
  --aug 5 \
  --lr 1e-3 \
  --loss_name BCE_loss \
  --scheduler_type customized_exponential \
  --val_metirc auc \
  --if_dropout \
  --if_maskout
```

## Validation

### 1) Image-only validation (`validation.py`)

Use `run/validation.py` for image-sequence tasks (single-sequence or multi-sequence):

```bash

python validation.py \
  --Task_index $TASK_INDEX \
  --Sequence_mode Single_sequence \  #Single_sequence or Multi_sequence
  --mdl_name $MDL_NAME \  #model_best_val_auc.pth
  --gt_or_pred $GT_OR_PRED \
  --num_classes 1 \
  --predict_file_name "Prediction_${MDL_NAME%.pth}_${GT_OR_PRED}.xlsx"
```

### 2) Multimodal validation (`validation_multimodal.py`)

Use `run/validation_multimodal.py` for tasks that combine image sequences
(single- or multi-sequence) with clinical variables:

```bash

python validation_multimodal.py \
  --Task_index $TASK_INDEX \
  --Sequence_mode Single_sequence_multimodal \  # Single_sequence_multimodal or Multi_sequence_modal
  --mdl_name $MDL_NAME \  #model_best_val_auc.pth
  --gt_or_pred $GT_OR_PRED \
  --metadata_to_extract age Ltype hrher4g SBRgrade MRLD \
  --num_classes 1 \
  --predict_file_name "Prediction_${MDL_NAME%.pth}_${GT_OR_PRED}.xlsx"
```

## Testing

### 1) Image-only testing (`test.py`)

Use `run/test.py` for image-sequence tasks (single-sequence or multi-sequence):

```bash
python test.py \
  --Task_index $TASK_INDEX \
  --Sequence_mode Single_sequence \  # Single_sequence or Multi_sequence
  --mdl_name $MDL_NAME \  # model_best_val_auc.pth
  --gt_or_pred $GT_OR_PRED \
  --num_classes 1 \
  --predict_file_name "Prediction_${MDL_NAME%.pth}_${GT_OR_PRED}.xlsx"
```

### 2) Multimodal testing (`test_multimodal.py`)

Use `run/test_multimodal.py` for tasks that combine image sequences
(single- or multi-sequence) with clinical variables:

```bash
python test_multimodal.py \
  --Task_index $TASK_INDEX \
  --Sequence_mode Single_sequence_multimodal \  # Single_sequence_multimodal or Multi_sequence_modal
  --mdl_name $MDL_NAME \
  --gt_or_pred $GT_OR_PRED \
  --metadata_to_extract age Ltype hrher4g SBRgrade MRLD \
  --num_classes 1 \
  --predict_file_name "Prediction_${MDL_NAME%.pth}_${GT_OR_PRED}.xlsx"
```
---

## Evaluation

Use `run/AUC_ROC.py` to compute performance metrics, including **AUROC**, **sensitivity**, **specificity**, and **accuracy**.

```bash
python AUC_ROC.py \
  --gt_or_pred "$gt_or_pred" \
  --Sequence_mode "$Sequence_mode" \
  --which_chk "$which_chk"  # typically set to "auc"
```

## Notes

- Set `--gt_or_pred` to:
  - `gt` for ground-truth segmentation inputs
  - `pred` for predicted-segmentation inputs

- `$FOLD_ID` should be one of: `0`, `1`, `2`, `3`, `4`.

- For `--Sequence_mode`:
  - `train.py`: `Single_sequence` or `Multi_sequence`
  - `train_multimodal.py`: `Single_sequence_multimodal` or `Multi_sequence_modal`

- In the current implementation, suffixes such as `_singlemodal` and `_multimodal` in model names are often used to represent **single-sequence** and **multi-sequence** image setups.

- Names containing `_meta_data` indicate that **clinical (metadata) variables** are used in addition to imaging inputs.

- As a result, identifier suffixes do not always map one-to-one to the final mode/folder names (`Single_sequence`, `Multi_sequence`, `Single_sequence_multimodal`, `Multi_sequence_modal`).  
  However, the actual behavior is consistent with each script configuration.

