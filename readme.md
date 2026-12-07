# Smart Parking Lot Occupancy Detection

A lightweight, end-to-end deep learning project for **Smart Parking Lot Occupancy Detection** (classifying parking spots as **Empty** or **Occupied** from camera patches), inspired by [Revising deep learning methods in parking lot occupancy detection](https://www.google.com/search?q=https%3A%2F%2Farxiv.org%2Fabs%2F2306.04288) (Martynova et al., 2024).

Designed to run **out of the box on Kaggle** (CPU or GPU) with a built-in synthetic parking-lot patch generator, while also supporting real-world benchmarks such as **PKLot**, **CNRPark**, **ACMPS**, **ACPDS**, and **SPKL**.

---

## Key Features

- **Zero-Setup Kaggle Execution**: Generates realistic parking spot patches (asphalt, lane markings, vehicles, shadows, and weather/lighting variations) automatically if no external dataset is attached.
- **Incremental Development**: Structured across three progressive versions:
  1. **v1 — Baseline CNN**: Data pipeline, visualization, and a lightweight CNN baseline (mAlexNet-style).
  2. **v2 — Augmentation & EfficientNet-B0**: Paper-aligned augmentations ($\pm 15^\circ$ rotation, horizontal flip, ImageNet normalization) and `EfficientNet-B0` backbone.
  3. **v3 — EfficientNet-P & Full Evaluation**: Custom dilated-convolution classification head inspired by EfficientNet-P, F1-score tracking, confusion matrix, inference visualization, and model checkpointing.
- **Imbalance-Aware Evaluation**: Uses **F1-score**, Precision, Recall, and Confusion Matrix as primary metrics.

---

## Project Structure

```text
smart-parking-occupancy/
├── smart_parking_occupancy.ipynb   # Main Kaggle notebook (updated across v1 -> v2 -> v3)
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## Methodology Overview

Following Martynova et al. (2024), parking lot occupancy detection is framed as **patch-based binary classification**:
- **Input**: Cropped RGB image patch of a single parking space, resized to `224 × 224`.
- **Augmentations**: Random rotation ($\pm 15^\circ$), random horizontal flip, and channel-wise normalization ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
- **Backbone & Custom Head (EfficientNet-P)**: `EfficientNet-B0` feature extractor followed by a custom dilated-convolution block (`Conv2d` with `dilation=2`, `BatchNorm2d`, `SiLU`) and feed-forward classifier.
- **Evaluation Metric**:
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

## Getting Started on Kaggle

1. Create a new **Kaggle Notebook** and upload `v1_baseline_setup.ipynb` (or paste the cells).
2. Click **File → Link to GitHub**, authorize your GitHub account, and select this repository.
3. Run the notebook and click **Save Version (Save & Run All)** to create your first commit on GitHub.
4. Repeat with **v2** and **v3** to build a clean commit history in your repository.

### Local Installation (Optional)

```bash
pip install -r requirements.txt
jupyter notebook smart_parking_occupancy.ipynb
```

---

## Reference

If you use this repository or build upon the architecture, please cite the original paper:

```bibtex
@article{martynova2024revising,
  title={Revising deep learning methods in parking lot occupancy detection},
  author={Martynova, Anastasia and Kuznetsov, Mikhail and Porvatov, Vadim and Tishin, Vladislav and Kuznetsov, Andrey and Semenova, Natalia and Kuznetsova, Ksenia},
  journal={arXiv preprint arXiv:2306.04288},
  year={2024}
}
```

## License

This project is released under the MIT License.
