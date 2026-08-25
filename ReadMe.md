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


![Predictions](assets/prediction_example1.jpg)


---

## Applications

This repository serves as a reference implementation for transformer-based semantic segmentation in geoscience and may be extended for

- Fault segmentation
- Salt segmentation
- Horizon interpretation
- Medical image segmentation
- Remote sensing

---

---

## Acknowledgements

This project builds upon prior work from the geophysics and computer vision communities.

- **F3 Netherlands Offshore Dataset**

  The seismic data used in this project originates from the publicly available F3 Block dataset introduced by:

  > Alaudah, Y., Michałowicz, M., Alfarraj, M., & AlRegib, G.
  > *A machine-learning benchmark for facies classification.*
  > Interpretation, 7(3), SE175–SE187, 2019.

- **Vision Transformer**

  The model implementation is inspired by the Vision Transformer introduced in:

  > Dosovitskiy, A., Beyer, L., Kolesnikov, A., et al.
  > *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale.*
  > ICLR 2021.

---

## References

```bibtex
@article{alaudah2019benchmark,
  title={A Machine Learning Benchmark for Facies Classification},
  author={Alaudah, Yazeed and Michałowicz, Maciej and Alfarraj, Motaz and AlRegib, Ghassan},
  journal={Interpretation},
  volume={7},
  number={3},
  pages={SE175--SE187},
  year={2019},
  publisher={Society of Exploration Geophysicists}
}
```

```bibtex
@inproceedings{dosovitskiy2021vit,
  title={An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author={Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and others},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2021}
}
```

## License

MIT License
