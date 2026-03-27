"""
=======================================================================
AI-Powered Medical Diagnosis System
Main Training Script

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

STUDENT STEP-BY-STEP GUIDE:
==============================

STEP 1 — Install dependencies:
    pip install -r requirements.txt

STEP 2 — Download the dataset:
    python data/download_datasets.py --create-structure
    # Then manually download from Kaggle and fill the folders

STEP 3 — Train the model (uses config/config.yaml):
    python train.py

    Or override any config value:
    python train.py --epochs 30 --batch-size 16 --model resnet50

STEP 4 — Evaluate on test set:
    python train.py --eval-only

STEP 5 — Run the web app:
    python app/app.py

EXPECTED OUTPUT DURING TRAINING:
    ======================================================================
    Epoch  1/20 | Train Loss: 0.4821 | Train Acc: 75.3% | Val Acc: 82.1%
    Epoch  2/20 | Train Loss: 0.3214 | Train Acc: 86.7% | Val Acc: 88.4%
    ...
    Epoch 12/20 | Train Loss: 0.1123 | Train Acc: 96.2% | Val Acc: 95.1%
    ✅ Best model saved | Val Acc = 95.1%
    ======================================================================

EXPECTED FINAL RESULTS (ResNet50 on Chest X-ray):
    Accuracy    : ~95.2%
    Recall      : ~96.2%  ← catches 96 out of 100 real pneumonia cases!
    AUC-ROC     : ~0.971
=======================================================================
"""

import argparse
import sys
import yaml
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset import get_dataloaders
from src.models.transfer_learning import build_model
from src.training.train import Trainer
from src.training.evaluate import evaluate_model
from src.utils.visualization import plot_training_history, plot_confusion_matrix


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the AI Medical Diagnosis model"
    )
    parser.add_argument("--config",    default="config/config.yaml")
    parser.add_argument("--model",     default=None,  help="Override model architecture")
    parser.add_argument("--epochs",    default=None,  type=int)
    parser.add_argument("--batch-size",default=None,  type=int)
    parser.add_argument("--lr",        default=None,  type=float)
    parser.add_argument("--eval-only", action="store_true", help="Skip training, only evaluate")
    return parser.parse_args()


def main():
    args   = parse_args()
    config = load_config(args.config)

    # Override config with CLI args
    if args.model:      config["model"]["architecture"]  = args.model
    if args.epochs:     config["training"]["epochs"]     = args.epochs
    if args.batch_size: config["training"]["batch_size"] = args.batch_size
    if args.lr:         config["training"]["learning_rate"] = args.lr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Main] Device: {device}")
    print(f"[Main] Config: {args.config}")

    # --- Load data ---
    print("\n[Step 1/4] Loading datasets...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir    = config["dataset"]["data_dir"],
        image_size  = config["dataset"]["image_size"],
        batch_size  = config["training"]["batch_size"],
        class_names = config["dataset"]["class_names"],
    )

    # --- Build model ---
    print("\n[Step 2/4] Building model...")
    model = build_model(
        architecture = config["model"]["architecture"],
        num_classes  = config["dataset"]["num_classes"],
        pretrained   = config["model"]["pretrained"],
        device       = device,
    )

    if not args.eval_only:
        # --- Train ---
        print("\n[Step 3/4] Training...")
        trainer = Trainer(
            model        = model,
            train_loader = train_loader,
            val_loader   = val_loader,
            config       = config["training"],
            device       = device,
        )
        history = trainer.train()

        # Plot training curves
        plot_training_history(history, save_path="outputs/visualizations/training_history.png")

    # --- Evaluate on test set ---
    print("\n[Step 4/4] Evaluating on test set...")
    results = evaluate_model(
        model        = model,
        test_loader  = test_loader,
        device       = device,
        class_names  = config["dataset"]["class_names"],
    )

    # Plot confusion matrix
    plot_confusion_matrix(
        cm          = results["confusion_matrix"],
        class_names = config["dataset"]["class_names"],
        save_path   = "outputs/visualizations/confusion_matrix.png",
    )

    print("\n[Main] All done!")
    print(f"[Main] Model saved at: {config['training']['model_save_path']}")
    print("[Main] Run 'python app/app.py' to start the web interface.")


if __name__ == "__main__":
    main()
