# Mask R-CNN Book Model

This folder contains the Step 2 training metrics.

The trained checkpoint `best.pt` is excluded from normal Git tracking because it
is approximately 176 MB and exceeds GitHub's standard file size limit. The
checkpoint is included in the local/final submission ZIP and can be regenerated
with:

```bash
python training/train_maskrcnn.py --epochs 15 --batch-size 2 --lr 0.005
```
