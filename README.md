```markdown
# Cheque Amount Recognition Project

This project focuses on recognizing the written amount on bank cheques using a multi-stage deep learning pipeline. The goal is to accurately extract the amount from cheque images, even with variations in handwriting and cheque layouts.

## Dataset

The project utilizes the `ashishkamra79/bofa_cheques` dataset, which consists of synthetic Bank of America cheques featuring a Hello Kitty background. The dataset provides various labels, including `written_amount`, `amount`, `payee`, `date`, `memo`, and `signature`. For this project, **1,000 images** were used, split into 80% for training and 20% for testing.

## Pipeline Overview

The recognition pipeline consists of several stages:

1.  **Bounding Box Extraction (YOLOv8n)**: Initially, YOLOv8n is used to detect text regions on the cheque. A heuristic is applied to select the widest box with its vertical center within a specific band (28%-72% of image height). A fallback heuristic based on ink projection is used if YOLO fails to detect any region. This YOLO-generated bounding box serves as the **ground truth for training** the subsequent DINOv2 detector.

2.  **Amount Region Detection (Fine-tuned DINOv2)**: A DINOv2 ViT-S/14 model is fine-tuned, with its last transformer block unfrozen, and a custom MLP decoder. This detector is trained with **IoU loss** to predict the bounding box (center_x, center_y, width, height) of the written amount directly from the cheque image. The input images are resized to 224x224 pixels for DINOv2, while internal processing often uses 256x512.

    *   **Architecture**: `[B, 3, 256, 512]` -> DINOv2 (last block trainable) -> `[B, 384]` -> Linear(384->256) -> ReLU -> Linear(256->128) -> ReLU -> Linear(128->4) -> Sigmoid -> (xc, yc, w, h)

3.  **Region Cropping**: The predicted bounding box from the DINOv2 detector is used to crop the relevant region of the cheque image. This cropped region is then resized to a fixed size of **384x64 pixels**, preparing it for the OCR model.

4.  **Amount Recognition (AmountRecognizerCTC)**: A custom Character-level Text Recognition (CTC) model is used to transcribe the text from the cropped image. This model is based on a transformer encoder architecture, directly predicting characters without an autoregressive decoder, which helps mitigate exposure bias and works well with limited data.

    *   **Architecture**: `[B, 3, 64, 384]` -> Conv2d patches 8x8 -> `[B, 384, d_model]` -> TransformerEncoder (3 layers) -> AdaptiveAvgPool -> `[B, MAX_LEN, d_model]` -> Linear -> `[B, MAX_LEN, vocab_size]` -> argmax per position -> predicted text

5.  **Latent Space Visualization (UMAP)**: Internal embeddings from the OCR encoder (128 dimensions from the TransformerEncoder) are extracted and projected into a 2D space using UMAP. These projections are colored by the magnitude of the amount (hundreds, thousands, tens of thousands) to analyze if the encoder has learned semantically distinct representations.

## Key Results

### Bounding Box Detection

*   **DINOv2 Detector fine-tuned**: Achieved a test IoU (Intersection over Union) of approximately **0.92** after 40 epochs of training, indicating high accuracy in localizing the amount region.

### OCR Recognition (AmountRecognizerCTC)

*   **Train Loss (CrossEntropy)**: ~0.94
*   **Test Loss (CrossEntropy)**: ~0.87

*   **OCR Performance (with YOLO GT bboxes)**:
    *   **Exact Match**: **96.50%**
    *   **CER (Character Error Rate)**: **0.13%**

### End-to-End Pipeline Performance

When combining the DINOv2 detector with the AmountRecognizerCTC:

*   **Exact Match**: **13.00%**
*   **CER**: **21.56%**

There is a significant drop in performance from the OCR-only evaluation (which uses ground truth bounding boxes) to the end-to-end pipeline. This suggests that errors introduced by the DINOv2 bounding box detector accumulate and negatively impact the OCR performance.

### Latent Space Analysis (UMAP + K-Means)

*   **UMAP Projection**: Visualizations show some separation of data points based on the magnitude of the amount, suggesting the OCR encoder learns representations that distinguish between 'hundreds', 'thousands', and 'tens of thousands'.
*   **K-Means Clustering**: Applying K-Means (K=3) on the UMAP 2D projections yielded:
    *   **Adjusted Rand Index (ARI)**: **0.1074** (close to random, indicating clusters do not perfectly align with magnitude labels)
    *   **Normalized Mutual Information (NMI)**: **0.1451** (low, suggesting weak correlation between clusters and magnitude labels)

While the UMAP visualization showed some promise, the K-Means metrics indicate that the learned latent space, when reduced to 2D, does not form perfectly distinct clusters purely based on the magnitude of the written amount.

## Setup and Usage

To run this project, ensure you have the required packages installed:

```python
pkgs = [
    "ftfy", "regex", "tqdm", "huggingface_hub",
    "datasets", "pandas", "Pillow", "ultralytics",
    "umap-learn", "seaborn", "scikit-learn",
]
# Install using pip: `pip install -q <package_names>`
```

**Hugging Face Token**: Remember to replace `HF_TOKEN = ""` with your actual Hugging Face token for dataset access.

```python
from huggingface_hub import login
HF_TOKEN = "your_huggingface_token"
login(token=HF_TOKEN, add_to_git_credential=False)
```

The notebook provides a complete walk-through from data loading and preprocessing to model training, evaluation, and latent space analysis. You can execute the cells sequentially to reproduce the results.
```
