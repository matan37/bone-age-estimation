# Pediatric Bone Age Estimation from Hand X-Rays

A deep learning model that predicts a child's **bone age** (in months) from a hand X-ray.
Doctors compare bone age with the child's real age to spot growth problems
(growth delay, hormonal disorders, early puberty). Today this is done by hand with an atlas,
which is slow and varies between radiologists.

Trained on the 12,611 images of the **RSNA Pediatric Bone Age Challenge**.

## Results

Validation set: **1,892 X-rays** the model never saw during training (15% hold-out, stratified by age).

| Model | Image size | Epochs | **MAE** | RMSE | **R²** |
|---|---|---|---|---|---|
| EfficientNet-B0 + sex input | 384 | 20 | **6.49 months** | 8.71 months | **0.955** |

Training took about 30 minutes on a single Tesla T4 (Kaggle).

**For context:** the RSNA 2017 challenge winner reached ~4.3 months MAE on the official test set
using larger models, hand cropping and ensembles. Agreement between expert radiologists is
usually in the 6–7 month range. (The numbers are not directly comparable because this project
uses a validation split, not the official test set.)

### Predicted vs true bone age
![Predicted vs true](docs/pred_vs_true.png)

Predictions stay close to the diagonal across the whole 0–19 year range.
The vertical stripes come from the labels themselves: radiologists assign bone age in
discrete steps, so the true values are not continuous.

### Where does the model look? (Grad-CAM)
![Grad-CAM examples](docs/gradcam_examples.png)

- Attention is mostly on the **carpal (wrist) bones and the bases of the metacarpals**,
  the same regions radiologists use in the Greulich–Pyle method.
- The model **ignores the "L" side markers and text** on the films, so there is no sign of
  shortcut learning from these artifacts.
- For older children, attention spreads across the hand, where the closing growth plates
  become the deciding factor.
- The largest error in the sample (true 84, predicted 69 months) is on a very dark,
  low-contrast image, which shows that image quality matters.

### Training curve
Train and validation MAE stay close to each other for all 20 epochs (final 6.42 vs 6.53),
so the model is **not overfitting**. Validation MAE was still slowly improving at the end,
so more epochs or a larger image size would likely help a bit more.

![Training curve](docs/training_curve.png)

## Method

- **Backbone:** EfficientNet-B0 pretrained on ImageNet (transfer learning)
- **Sex as a second input:** girls' bones mature earlier, so sex goes through a small dense layer
  and is concatenated with the image features
- **Target:** bone age normalized with the training mean/std, trained with L1 loss (= MAE)
- **Training:** AdamW, cosine learning-rate schedule, mixed precision, best checkpoint by val MAE
- **Augmentation:** rotation, shift, scale, horizontal flip, brightness/contrast
- **Pre-processing:** images resized once to 512×512 (5 min) so each epoch is fast
- **Explainability:** Grad-CAM on the last convolutional block

## Project structure

```
├── src/
│   ├── dataset.py     # Dataset, augmentations, stratified split
│   ├── model.py       # CNN + sex input -> regression head
│   ├── gradcam.py     # Grad-CAM + heat map overlay
│   └── utils.py       # seed, device, checkpoint loading
├── notebooks/
│   └── kaggle_training.ipynb   # the exact run that produced the results above
├── docs/              # result plots used in this README
├── prepare_data.py    # resize images once for faster training
├── train.py           # training loop, saves checkpoints/best.pt
├── evaluate.py        # metrics, plots, Grad-CAM examples
└── app.py             # Gradio demo
```

## Dataset

[RSNA Bone Age on Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age)

- `boneage-training-dataset.csv` → columns `id`, `boneage` (months), `male`
- `boneage-training-dataset/` → `<id>.png` images

The official test set has no labels in this release, so 15% of the training data is held out for validation.

## How to run

### Kaggle Notebook (free GPU)
1. New notebook → **Add Input** → `kmader/rsna-bone-age` → **Accelerator: GPU**, **Internet: On**
2. Get this code into `/kaggle/working` (git clone, or upload it as a dataset)
3. Run:
```bash
DATA=/kaggle/input/datasets/kmader/rsna-bone-age
python prepare_data.py --src $DATA/boneage-training-dataset/boneage-training-dataset --dst /kaggle/working/images_512
python train.py --csv $DATA/boneage-training-dataset.csv --img-dir /kaggle/working/images_512 --epochs 20 --num-workers 4 --out-dir /kaggle/working/checkpoints
python evaluate.py --ckpt /kaggle/working/checkpoints/best.pt --val-csv /kaggle/working/checkpoints/val_split.csv --img-dir /kaggle/working/images_512 --out-dir /kaggle/working/outputs
```
See `notebooks/kaggle_training.ipynb` for the full run with outputs.

### Local
```bash
pip install -r requirements.txt
python prepare_data.py --src <path>/boneage-training-dataset --dst data/images_512
python train.py --csv <path>/boneage-training-dataset.csv --img-dir data/images_512
python evaluate.py --img-dir data/images_512
```

Quick sanity check before a full run: `python train.py --limit 200 --epochs 2`

### Demo
```bash
python app.py --ckpt checkpoints/best.pt
```
Upload a hand X-ray, choose the sex, and get the predicted bone age with a Grad-CAM heat map.

## Possible improvements
- Crop the hand region before training (removes background and markers)
- Larger image size (512) and more epochs
- Ensemble of several models, which also gives an uncertainty estimate
- Evaluate on an external dataset

## Disclaimer
Educational / portfolio project. Not a medical device and not for clinical use.
