# Vision Transformer for Seismic Horizon Segmentation

A PyTorch implementation of a Vision Transformer (ViT) for semantic segmentation of seismic horizons on the F3 seismic dataset.

This project demonstrates how transformer-based vision architectures can be applied to geophysical interpretation by learning to segment geological horizons directly from seismic images.

---

## Overview

Traditional CNN-based segmentation models such as U-Net have been widely used for seismic interpretation. This project explores the use of Vision Transformers (ViTs) for dense prediction, leveraging self-attention to capture long-range spatial dependencies within seismic images.

The repository provides:

- Vision Transformer segmentation model implemented in PyTorch
- Training pipeline
- Evaluation script
- Interactive Jupyter notebook for visualization
- Support for NPZ-based seismic datasets

---

## Repository Structure

```text
vit-seismic-segmentation/
│
├── assets/                 # Images used in README
├── checkpoints/            # Saved trained models
├── models/
│   └── vit_segmentation.py
│
├── dataset.py              # Dataset loader
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── demo.ipynb              # Visualization notebook
├── requirements.txt
└── README.md
```

---

## Dataset Format

Each training sample is stored as an individual `.npz` file.

```text
sample_001.npz
```

Contents:

```
arr_0 : seismic image
arr_1 : binary segmentation mask
```

Both arrays are expected to have dimensions

```
(H, W)
```

Example:

```python
sample = np.load("sample_001.npz")

image = sample["arr_0"]
mask  = sample["arr_1"]
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/vit-seismic-segmentation.git

cd vit-seismic-segmentation
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training

```bash
python train.py \
    --data_dir /path/to/dataset \
    --epochs 50 \
    --batch_size 8
```

---

## Evaluation

```bash
python evaluate.py \
    --data_dir /path/to/test_data \
    --checkpoint checkpoints/best_model.pth
```

---

## Demo

The repository includes an interactive notebook:

```
demo.ipynb
```

which loads a trained model and visualizes

- Input seismic image
- Ground truth horizon
- Model prediction

---

## Model

- Framework: PyTorch
- Backbone: Vision Transformer (ViT)
- Task: Binary semantic segmentation
- Loss: Binary Cross Entropy + Dice Loss
- Optimizer: AdamW

---

## Example Results

After training, predictions can be visualized directly inside `demo.ipynb`.

*(Add a screenshot here later inside assets/ and reference it below.)*

```markdown
![Predictions](assets/prediction_example.jpg)
```

---

## Applications

This repository serves as a reference implementation for transformer-based semantic segmentation in geoscience and may be extended for

- Fault segmentation
- Salt segmentation
- Horizon interpretation
- Medical image segmentation
- Remote sensing

---

## License

MIT License
