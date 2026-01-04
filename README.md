# ViT Bird Species Classifier

Vision Transformer (ViT) based bird species classification using PyTorch + timm.
This repo is organized to run training, evaluation, and inference end-to-end.

## Project Overview
- Model: ViT (timm `vit_small_patch16_224`)
- Task: image classification of bird species
- Outputs: checkpoints, class mapping, metrics, confusion matrix

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Expectations
No dataset is included. Provide your own dataset with the following structure:
```
dataset/
  train/
    class_a/
      img1.jpg
    class_b/
      img2.jpg
  val/
    class_a/
      img3.jpg
    class_b/
      img4.jpg
```

Class folder names become labels. The class order is derived from folder names.

## Training
```powershell
python .\scripts\train.py --config .\config.yaml
```

Optional overrides:
```powershell
python .\scripts\train.py --epochs 30 --batch-size 32 --lr 0.0001
```

## Evaluation
```powershell
python .\scripts\eval.py --config .\config.yaml
```

This writes:
- `outputs/metrics/classification_report.csv`
- `outputs/metrics/confusion_matrix.csv`
- `outputs/metrics/confusion_matrix.png`

## Inference / Predict
```powershell
python .\scripts\predict.py --config .\config.yaml --input .\predict_images
```

You can also pass a single image file to `--input`.

## Metrics
Evaluation reports include:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Notes
- CPU and GPU are supported (`device: auto` in `config.yaml`).
- Large files (datasets and weights) are intentionally ignored by `.gitignore`.
