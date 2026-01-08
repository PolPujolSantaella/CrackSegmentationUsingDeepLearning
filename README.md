# Automatic Crack Segmentation Using Deep Learning

This project implements a **Semantic Segmentation** solution for the automatic detection of structural cracks in infrastructure surfaces (asphalt and concrete) using a **U-Net architecture**.

The system performs **pixel-wise classification** to distinguish between:

- **Crack** (Positive Class)
- **Background** (Negative Class)

---

## 📊 Performance Summary

The model was trained for **20 epochs** using a **hybrid loss function (BCE + Dice Loss)** to address the severe class imbalance, where the background occupies approximately **98% of the pixels**.

| Metric | Value | Interpretation |
|------|------|---------------|
| **Accuracy** | 98.50% | Overall percentage of correctly classified pixels |
| **IoU (Jaccard Index)** | 67.79% | Overlap between prediction and ground truth |
| **F1-Score (Dice)** | 79.46% | Effectiveness in handling the minority crack class |

---

## 📁 Project Structure

```plaintext
├── data/
│   ├── train_img/       # Original training images (.jpg)
│   ├── train_lab/       # Binary ground truth masks (.png)
│   ├── test_img/        # Original testing images (.jpg)
│   └── test_lab/        # Binary testing masks (.png)
├── outputs/
│   ├── visuals/         # Model prediction samples
│   ├── best_model.pth   # Saved model weights
│   └── loss_plot.png    # Training loss convergence plot
├── src/
│   ├── dataset.py       # Data loading and ImageNet normalization
│   ├── eval.py          # Quantitative metric logic (IoU, F1)
│   ├── model.py         # U-Net architecture implementation
│   ├── train.py         # Training loop logic
│   └── utils.py         # Helper functions
├── AutomaticCrackSegmentation.pdf  # Technical report
├── main.py              # Main entry point for the pipeline
├── requirements.txt     # Project dependencies
├── test.py              # Script for evaluation on the test set
└── train.py             # Script to trigger the training process
```

## 🛠️ Installation and Requirements

- Python 3.8+
- NVIDIA GPU recommended for CUDA acceleration

### Installation

```bash
pip install -r requirements.txt
```

### Main Dependencies

- `torch`, `torchvision` - Deep learning framework
- `opencv-python` - Image processing
- `sckit-learn` - Evaluation metrics
- `matplotlib`, `tqdm` - Visualization and progress tracking

## 🚀 Usage Guide

### 1. Data Pre-processing

- Images are resized to **256 × 256** pixels.
- Pixel values are normalized using **ImageNet statistics**:

\[
\mu = [0.485, 0.456, 0.406], \quad
\sigma = [0.229, 0.224, 0.225]
\]

---

### 2. Training

Train the model using optimized hyperparameters:

- **Optimizer**: Adam  
- **Learning Rate**: \(1 \times 10^{-4}\)  
- **Batch Size**: 16  

```bash
python train.py
```

The training pipeline uses Automatic Mixed Precision (AMP) to optimize GPU memory usage and training speed.

### 3. Evaluation
Evaluate the trained model on the independent test set:

```bash
python test.py
```

### 4. Full Pipeline
Run the entire workflow (training + testing):

```bash
python main.py
```
