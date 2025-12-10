# Model Evaluation Package for Reviewers

This package contains the code and sample data to evaluate our multimodal fusion model for **broccoli glucoraphanin content prediction**. We provide the trained model weights and a small sample dataset to verify the model's functionality and performance.

## Contents

- `train_multimodal.py` - Main script for running evaluation
- `cfg/multimodal_fusion.yaml` - Model configuration file
- `model_ckpt/` - Directory to place the model weights
- `sample_data/` - Sample dataset (Images, Labels, and Features)
- `models/`, `data/`, `ops/`, `utils/` - Source code modules
- `requirements.txt` - Python dependencies

## Quick Start

### 1. Install Dependencies

Ensure you have Python installed, then install the required packages:

```bash
pip install -r requirements.txt
```

**Key Dependencies:** PyTorch, PyTorch Lightning, timm, pandas, scikit-learn, opencv-python, matplotlib.

### 2. Prepare Model Checkpoints

This evaluation package requires **two checkpoint files**:

1.  **Full Multimodal Model Checkpoint** (`best_model_weights.ckpt`) - Contains the complete trained multimodal fusion model
2.  **Image Backbone Checkpoint** (`fasternet-epoch=94-val_mse_loss=0.0217.ckpt`) - The pre-trained FasterNet-L backbone used by the multimodal model

Please organize the checkpoint files as follows:

```bash
# Create the necessary directory structure
mkdir -p model_ckpt/fasternet_l_parallel_bra_finetuned

# Place the checkpoint files:
# - Copy best_model_weights.ckpt to model_ckpt/
# - Copy fasternet-epoch=94-val_mse_loss=0.0217.ckpt to model_ckpt/fasternet_l_parallel_bra_finetuned/
```

Pre-trained models can be downloaded here: [https://pan.quark.cn/s/2e3087427359]

**Expected directory structure:**
```
model_ckpt/
├── best_model_weights.ckpt
└── fasternet_l_parallel_bra_finetuned/
    └── fasternet-epoch=94-val_mse_loss=0.0217.ckpt
```

### 3. Run Evaluation

Run the following command to evaluate the model on the provided sample data:

```bash
python train_multimodal.py -c ./cfg/multimodal_fusion.yaml --ckpt_path ./model_ckpt/best_model_weights.ckpt --gpus 0
```

> **Note**: If you do not have a GPU, you can remove the `--gpus 0` argument to run on CPU.

### 4. Expected Output

The script will:
1.  Load the model weights.
2.  Load the sample data from `sample_data/`.
3.  Perform inference.
4.  Print the **MSE** (Mean Squared Error) and **R²** metrics.
5.  Generate a scatter plot: `model_ckpt/multimodal_fasternet_biformer_prediction_scatter.png`.

> **Note**: The sample data contains only a few samples for demonstration purposes. 
> Performance metrics on this tiny dataset are not representative of the model's 
> actual capabilities. Please refer to the manuscript for comprehensive evaluation 
> results on the full dataset.

## Data Description

The `sample_data/` folder contains a small subset of data for testing:

*   **`images/`**: Contains sample broccoli images.
*   **`labels.csv`**: Contains image filenames and their corresponding true glucoraphanin content values.
*   **`features.csv`**: Contains the 12 morphological (text) features corresponding to each image.

## Model Architecture

Our proposed model is an end-to-end multimodal network:
-   **Image Branch**: FasterNet-L (pre-trained on ImageNet, fine-tuned).
-   **Text Branch**: MLP encoding for 12 agronomic traits.
-   **Fusion Module**: Cross-Attention mechanism to fuse image and text features.
-   **Prediction Head**: Regression layers predicting the final content value.

## Contact

For any issues during testing, please refer to the manuscript or contact the authors.
