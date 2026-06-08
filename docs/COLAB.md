# Google Colab Training Guide

Use this guide to run Step 2 training on Google Colab with a GPU.

## 1. Prepare Local Files
From `c:\Users\mcm\Desktop\task`, create a project zip:

```powershell
Compress-Archive -Path .\xis-cv-assessment -DestinationPath .\xis-cv-assessment.zip -Force
```

You will upload these two files to Colab:
- `xis-cv-assessment.zip`
- `Task Project.v1i.coco-segmentation.zip`

## 2. Start Colab With GPU
In Google Colab:

1. Open a new notebook.
2. Go to `Runtime > Change runtime type`.
3. Set `Hardware accelerator` to `T4 GPU`.
4. Click `Save`.

Check the GPU:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
```

## 3. Upload Files
Run this cell and upload both zip files:

```python
from google.colab import files
uploaded = files.upload()
```

## 4. Unzip Project And Dataset

```python
import zipfile
from pathlib import Path

with zipfile.ZipFile("xis-cv-assessment.zip", "r") as z:
    z.extractall(".")

project = Path("xis-cv-assessment")
print(project.exists())
```

## 5. Install Dependencies

```python
%cd /content/xis-cv-assessment
!pip install -q pycocotools opencv-python opencv-contrib-python
```

Colab already includes PyTorch and Torchvision. If imports fail, run:

```python
!pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 6. Prepare COCO Splits

```python
!python training/prepare_coco_splits.py --zip "/content/Task Project.v1i.coco-segmentation.zip"
```

Expected output:

```text
{'train': 49, 'val': 14, 'test': 7}
```

## 7. Train Mask R-CNN

Start with a 1-epoch sanity run:

```python
!python training/train_maskrcnn.py --epochs 1 --batch-size 2 --lr 0.005
```

Then run final training:

```python
!python training/train_maskrcnn.py --epochs 15 --batch-size 2 --lr 0.005
```

If Colab runs out of GPU memory, lower the batch size:

```python
!python training/train_maskrcnn.py --epochs 15 --batch-size 1 --lr 0.005
```

## 8. View Metrics

```python
import pandas as pd

metrics = pd.read_csv("models/maskrcnn_book/metrics.csv")
metrics.tail()
```

Plot losses and validation metrics:

```python
import matplotlib.pyplot as plt

metrics.plot(x="epoch", y=["train_loss", "val_loss"], marker="o")
plt.grid(True)
plt.show()

metrics.plot(x="epoch", y=["mask_iou_mean", "map_50", "map_50_95", "precision", "recall", "f1"], marker="o")
plt.grid(True)
plt.show()
```

## 9. Run Inference

```python
!python inference/predict_maskrcnn.py \
  --image dataset/raw/book_001.jpg \
  --weights models/maskrcnn_book/best.pt \
  --output inference/output_maskrcnn.jpg
```

Display the result:

```python
from IPython.display import Image, display
display(Image("inference/output_maskrcnn.jpg"))
```

## 10. Download Results

```python
from google.colab import files

files.download("models/maskrcnn_book/best.pt")
files.download("models/maskrcnn_book/metrics.csv")
files.download("inference/output_maskrcnn.jpg")
```

## Notes
- The training script automatically uses CUDA when Colab GPU is enabled.
- Keep `best.pt`, `metrics.csv`, and the inference image for the Step 2 submission.
- If the Colab session disconnects, rerun setup and training from the latest available checkpoint.
