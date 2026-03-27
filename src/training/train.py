"""
=======================================================================
AI-Powered Medical Diagnosis System
Model Training Module

KKR GenAI Innovations | https://kkrgenaiinnovations.com/
=======================================================================

PURPOSE:
    Provides the Trainer class that handles the full training loop:
      - Forward pass
      - Loss computation
      - Backpropagation
      - Validation
      - Early stopping
      - Model checkpointing

HOW TO RUN:
    python src/training/train.py --config config/config.yaml
=======================================================================
"""

import os
import time
import copy
import logging
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm


# -----------------------------------------------------------------------
# Trainer Class
# -----------------------------------------------------------------------

class Trainer:
    """
    Manages the complete model training workflow.

    Args:
        model       : PyTorch model
        train_loader: Training DataLoader
        val_loader  : Validation DataLoader
        config      : Dict with training hyperparameters
        device      : 'cuda' or 'cpu'

    STUDENT NOTE:
        The training loop has 3 key steps per batch:
          1. Forward pass  → compute predictions
          2. Loss          → measure how wrong we are
          3. Backward pass → compute gradients and update weights
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: Optional[str] = None,
    ):
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.config       = config
        self.device       = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)

        # --- Loss function ---
        # CrossEntropyLoss = Softmax + Negative Log Likelihood
        # Perfect for multi-class classification
        self.criterion = nn.CrossEntropyLoss()

        # --- Optimiser ---
        self.optimizer = self._build_optimizer()

        # --- Learning rate scheduler ---
        self.scheduler = self._build_scheduler()

        # --- Tracking ---
        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
        }
        self.best_val_acc = 0.0
        self.best_model_weights = None
        self.epochs_no_improve  = 0

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        self.logger = logging.getLogger(__name__)

    # ---- Optimiser builder ----

    def _build_optimizer(self) -> optim.Optimizer:
        lr = self.config.get("learning_rate", 1e-4)
        wd = self.config.get("weight_decay", 1e-4)
        opt_name = self.config.get("optimizer", "adam").lower()

        if opt_name == "adam":
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "adamw":
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            return optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    # ---- Scheduler builder ----

    def _build_scheduler(self):
        sched_name = self.config.get("scheduler", "cosine").lower()
        epochs     = self.config.get("epochs", 20)

        if sched_name == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        elif sched_name == "plateau":
            return ReduceLROnPlateau(self.optimizer, patience=3, factor=0.5)
        else:
            return None

    # ---- One epoch of training ----

    def _train_one_epoch(self) -> Dict[str, float]:
        """Runs one full pass over the training data."""
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(self.train_loader, desc="  Training", leave=False, unit="batch")

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss    = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Accumulate stats
            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return {
            "loss": total_loss / total,
            "acc":  correct / total * 100,
        }

    # ---- One epoch of validation ----

    def _validate_one_epoch(self) -> Dict[str, float]:
        """Runs one full pass over the validation data (no gradients)."""
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="  Validating", leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss    = self.criterion(outputs, labels)

                total_loss += loss.item() * images.size(0)
                preds       = outputs.argmax(dim=1)
                correct    += (preds == labels).sum().item()
                total      += images.size(0)

        return {
            "loss": total_loss / total,
            "acc":  correct / total * 100,
        }

    # ---- Full training loop ----

    def train(self) -> Dict:
        """
        Runs the complete training loop with early stopping.

        Returns:
            history dict with train/val loss and accuracy per epoch

        Example Output:
            ╔═══════════════════════════════════════════════════════╗
            ║  Epoch  1/20 | Train Loss: 0.4821 | Train Acc: 75.3% ║
            ║              |  Val  Loss: 0.3912 |  Val  Acc: 82.1% ║
            ╚═══════════════════════════════════════════════════════╝
            [Best model saved: Val Acc = 82.1%]
        """
        epochs   = self.config.get("epochs", 20)
        patience = self.config.get("early_stopping_patience", 5)
        save_path = self.config.get("model_save_path", "outputs/models/best_model.pth")

        self.logger.info("=" * 60)
        self.logger.info("   STARTING TRAINING")
        self.logger.info(f"   Device  : {self.device}")
        self.logger.info(f"   Epochs  : {epochs}")
        self.logger.info(f"   Patience: {patience}")
        self.logger.info("=" * 60)

        start_time = time.time()

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            # --- Train & Validate ---
            train_stats = self._train_one_epoch()
            val_stats   = self._validate_one_epoch()

            # --- Scheduler step ---
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_stats["loss"])
                else:
                    self.scheduler.step()

            # --- Record history ---
            self.history["train_loss"].append(train_stats["loss"])
            self.history["train_acc"].append(train_stats["acc"])
            self.history["val_loss"].append(val_stats["loss"])
            self.history["val_acc"].append(val_stats["acc"])

            # --- Print progress ---
            elapsed = time.time() - epoch_start
            lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_stats['loss']:.4f} | Train Acc: {train_stats['acc']:.1f}% | "
                f"Val Loss: {val_stats['loss']:.4f} | Val Acc: {val_stats['acc']:.1f}% | "
                f"LR: {lr:.6f} | {elapsed:.1f}s"
            )

            # --- Save best model ---
            if val_stats["acc"] > self.best_val_acc:
                self.best_val_acc        = val_stats["acc"]
                self.best_model_weights  = copy.deepcopy(self.model.state_dict())
                self.epochs_no_improve   = 0

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    "epoch":       epoch,
                    "model_state": self.best_model_weights,
                    "val_acc":     self.best_val_acc,
                    "config":      self.config,
                }, save_path)
                self.logger.info(f"   ✅ Best model saved | Val Acc = {self.best_val_acc:.1f}%")

            else:
                self.epochs_no_improve += 1
                if self.epochs_no_improve >= patience:
                    self.logger.info(
                        f"   ⏹  Early stopping triggered at epoch {epoch} "
                        f"(no improvement for {patience} epochs)"
                    )
                    break

        total_time = (time.time() - start_time) / 60
        self.logger.info(f"\nTraining complete in {total_time:.1f} minutes")
        self.logger.info(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")

        # Restore best weights
        if self.best_model_weights:
            self.model.load_state_dict(self.best_model_weights)

        return self.history
