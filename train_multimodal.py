import os
import torch
import yaml
from argparse import ArgumentParser, Namespace
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import WandbLogger
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

from utils.utils import load_cfg, merge_args_cfg, print_model, str2list
from data.data_api import LitDataModule
from models.model_api import MultiModalLitModel

def plot_results(predictions, labels, output_dir, model_name):
    """Saves prediction scatter plot."""
    
    # Plot Prediction Scatter Plot
    plt.figure()
    plt.scatter(labels, predictions, alpha=0.5)
    plt.plot([labels.min(), labels.max()], [labels.min(), labels.max()], 'r--')
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    scatter_path = os.path.join(output_dir, f"{model_name}_prediction_scatter.png")
    plt.savefig(scatter_path)
    plt.close()
    print(f"Prediction scatter plot saved to {scatter_path}")

def main(hparams):
    # --- 1. Initialize Data ---
    dm, _ = LitDataModule(hparams=hparams)
    
    # --- 2. Initialize or Load Model ---
    if not hparams.ckpt_path:
        raise ValueError("Must provide --ckpt_path for evaluation.")
    
    print(f"--- Loading model from {hparams.ckpt_path} ---")
    model = MultiModalLitModel.load_from_checkpoint(hparams.ckpt_path, hparams=hparams)

    print_model(model)
    
    # --- 3. Initialize Trainer ---
    trainer = pl.Trainer(
        gpus=hparams.gpus,
        accelerator="gpu",
        strategy=hparams.strategy,
        precision=hparams.precision,
        logger=False # No logging needed for simple review
    )

    # --- 4. Test and Predict ---
    print(f"--- Starting evaluation on checkpoint: {hparams.ckpt_path} ---")

    trainer.test(model=model, datamodule=dm)
    predictions_list = trainer.predict(model, datamodule=dm)
    
    # --- 5. Process and Plot Results ---
    predictions = []
    true_labels = []

    for batch_output in predictions_list:
        batch_preds, batch_labels = batch_output
        predictions.append(batch_preds.cpu())
        true_labels.append(batch_labels.cpu())

    predictions = torch.cat(predictions).numpy().flatten()
    true_labels = torch.cat(true_labels).numpy().flatten()

    output_dir = os.path.dirname(hparams.ckpt_path)
    # Add final metrics printout
    final_mse = mean_squared_error(true_labels, predictions)
    final_r2 = r2_score(true_labels, predictions)
    print(f'\n--- Final Test Performance ---')
    print(f'  - MSE: {final_mse:.8f}')
    print(f'  - R²:  {final_r2:.5f}')

    plot_results(predictions, true_labels, output_dir, hparams.model_name)
    
    print("--- Process Finished ---")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('-c', '--cfg', type=str, required=True, help='Path to the configuration file.')
    parser.add_argument('-g', "--gpus", type=str, default=None)
    parser.add_argument('--eval_only', action='store_true', help="Set to only run evaluation on a trained model.")
    parser.add_argument('--ckpt_path', type=str, default=None, help="Path to the checkpoint for evaluation.")
    parser.add_argument('--backbone_cfg', type=str, default=None, help="Path to the backbone's .yaml config file, required if using a .pth for image_checkpoint_path.")
    
    args = parser.parse_args()
    cfg = load_cfg(args.cfg)
    hparams = merge_args_cfg(args, cfg)

    # --- Final Fix: Correctly parse the --gpus argument ---
    # The PTL Trainer expects an int or a list of ints, not a string.
    if isinstance(hparams.gpus, str):
        hparams.gpus = str2list(hparams.gpus)
    
    # Create checkpoint directory if it doesn't exist
    os.makedirs(hparams.model_ckpt_dir, exist_ok=True)

    main(hparams)