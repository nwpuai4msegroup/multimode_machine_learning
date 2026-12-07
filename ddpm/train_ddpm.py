"""Train the conditional DDPM for microstructure generation.

This script reproduces the DDPM training shown in Fig. 3 and the loss curve in
Fig. 4(a). It trains a conditional U-Net to denoise BSE micrographs conditioned
on the four heat-treatment parameters (T1, t1, T2, t2), with classifier-free
guidance (condition dropout), gradient accumulation, EMA weight averaging, and
a linear-warmup + cosine-annealing learning-rate schedule.

Run from the repository root:

    python ddpm/train_ddpm.py

All data/checkpoint paths are configured in ``config.py``.
"""
import glob
import os
import signal
import sys
from datetime import datetime

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

# Make the repository root importable so ``config`` and ``common`` are found.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from common.ddpm import (
    ConditionalUNet,
    EMA,
    forward_diffusion_sample,
    make_diffusion_schedule,
)

# Headless backend and font settings (must be set before importing pyplot).
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
IMG_SIZE = config.IMG_SIZE
BATCH_SIZE = 8
GRAD_ACCUM_STEPS = 4          # effective batch size = 8 * 4 = 32
LR = 1e-4
EPOCHS = 1000                 # total epochs reported in the manuscript
WARMUP_EPOCHS = 200
TIMESTEPS = config.TIMESTEPS
EMA_DECAY = 0.999
DROPOUT_RATE = 0.15
CFG_DROP_PROB = 0.1           # condition-drop probability for CFG

# ---------------------------------------------------------------------------
# Paths (see config.py)
# ---------------------------------------------------------------------------
TRAIN_IMG_DIR = config.TRAIN_IMG_DIR
TRAIN_CSV_PATH = config.TRAIN_CSV_PATH
TEST_IMG_DIR = config.TEST_IMG_DIR
TEST_CSV_PATH = config.TEST_CSV_PATH
CHECKPOINT_DIR = config.CHECKPOINT_DIR

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[{datetime.now()}] Using device: {device}")
print(f"[{datetime.now()}] Checkpoints will be saved to: {CHECKPOINT_DIR}")

# Precomputed diffusion schedule.
betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = (
    make_diffusion_schedule(TIMESTEPS, device)
)

# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomChoice([
        transforms.RandomRotation((0, 0)),
        transforms.RandomRotation((90, 90)),
        transforms.RandomRotation((180, 180)),
        transforms.RandomRotation((270, 270)),
    ]),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


class TitaniumDataset(Dataset):
    """Loads 512x512 grayscale micrographs and their 4-d process labels.

    Labels are normalized to [0, 1] using the per-dataset min/max so they can
    be passed to ``ConditionEmbeddings``.
    """

    def __init__(self, img_dir, csv_path, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        df = pd.read_csv(csv_path)
        self.img_paths = []
        self.labels_list = []
        for _, row in df.iterrows():
            filename = row.iloc[0]
            img_path = os.path.join(self.img_dir, filename)
            if os.path.exists(img_path):
                self.img_paths.append(img_path)
                self.labels_list.append(row.iloc[1:5].values.astype(np.float32))
        self.labels = np.array(self.labels_list)
        self.min_vals = np.min(self.labels, axis=0)
        self.max_vals = np.max(self.labels, axis=0)
        self.norm_labels = (self.labels - self.min_vals) / (self.max_vals - self.min_vals + 1e-8)

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        image = Image.open(self.img_paths[idx]).convert("L")
        label = self.norm_labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)


def load_test_images(img_dir, csv_path, target_conditions, img_size=512):
    """Load the test-set images grouped by their process-condition tuple."""
    df = pd.read_csv(csv_path)
    test_data = {tuple(c): [] for c in target_conditions}
    for _, row in df.iterrows():
        filename = row.iloc[0]
        cond_vals = row.iloc[1:5].values.astype(np.float32)
        cond_tuple = tuple(cond_vals)
        if cond_tuple not in test_data:
            continue
        img_path = os.path.join(img_dir, filename)
        if not os.path.exists(img_path):
            print(f"[Test Warning] Missing: {img_path}")
            continue
        img = Image.open(img_path).convert("L")
        if img.size != (img_size, img_size):
            img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
        test_data[cond_tuple].append(test_transform(img))
    return test_data


@torch.no_grad()
def evaluate_test_loss(model, test_data, train_min, train_max, fixed_ts, loss_fn):
    """Mean MSE over the fixed timesteps and all test images."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    for cond_tuple, img_list in test_data.items():
        if not img_list:
            continue
        cond_np = np.array(cond_tuple, dtype=np.float32)
        denom = train_max - train_min
        denom[denom == 0] = 1.0
        cond_norm = (cond_np - train_min) / denom
        cond_tensor = torch.tensor(cond_norm, device=device).float()
        imgs = torch.stack(img_list).to(device)
        n_imgs = imgs.shape[0]
        for t_val in fixed_ts:
            t = t_val.unsqueeze(0).expand(n_imgs)
            x_t, noise = forward_diffusion_sample(
                imgs, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod
            )
            noise_pred = model(x_t, t, cond_tensor.unsqueeze(0).expand(n_imgs, -1))
            loss = loss_fn(noise_pred, noise)
            total_loss += loss.item() * n_imgs
            total_count += n_imgs
    return total_loss / total_count if total_count > 0 else float("nan")


def find_latest_checkpoint(checkpoint_dir):
    """Return the most recently modified checkpoint, if any."""
    patterns = [
        os.path.join(checkpoint_dir, "*_interrupted.pth"),
        os.path.join(checkpoint_dir, "ddpm_512_epoch_*.pth"),
    ]
    candidates = []
    for p in patterns:
        candidates.extend(glob.glob(p))
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def main():
    train_dataset = TitaniumDataset(TRAIN_IMG_DIR, TRAIN_CSV_PATH, transform=train_transform)
    raw_labels = train_dataset.labels
    _, class_indices, counts = np.unique(raw_labels, axis=0, return_inverse=True, return_counts=True)

    # Class-balanced sampling across the 25 process categories.
    class_weights = 1.0 / counts
    samples_weight = class_weights[class_indices]
    sampler = WeightedRandomSampler(
        torch.from_numpy(samples_weight).double(), num_samples=len(samples_weight)
    )
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=False,
        sampler=sampler, num_workers=4, pin_memory=True,
    )

    # Unseen test conditions used for the held-out loss curve (Fig. 4).
    test_conditions = [
        [900, 4, 790, 2],
        [1000, 3, 730, 3],
        [1100, 3, 760, 1],
    ]
    N_T_FIXED = 100
    TEST_EVAL_EVERY = 10
    EMA_ALPHA = 0.9  # smoothing factor for the logged loss, unrelated to EMA_DECAY

    fixed_ts = torch.linspace(0, TIMESTEPS - 1, N_T_FIXED).long().to(device)
    test_data = load_test_images(TEST_IMG_DIR, TEST_CSV_PATH, test_conditions)
    for cond, imgs in test_data.items():
        print(f"[Test] Condition {list(cond)}: {len(imgs)} images")

    model = ConditionalUNet(dropout_rate=DROPOUT_RATE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    ema = EMA(model, decay=EMA_DECAY)
    loss_fn = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler()

    # Linear warm-up followed by cosine annealing.
    scheduler_warmup = LambdaLR(optimizer, lr_lambda=lambda epoch: (epoch + 1) / WARMUP_EPOCHS)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-5)
    scheduler = SequentialLR(
        optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[WARMUP_EPOCHS]
    )

    RESUME_PATH = find_latest_checkpoint(CHECKPOINT_DIR)
    start_epoch = 0
    train_losses, train_losses_ema = [], []
    test_epochs, test_losses_raw, test_losses_ema = [], [], []

    if RESUME_PATH:
        print(f"[{datetime.now()}] Resuming from {RESUME_PATH}")
        checkpoint = torch.load(RESUME_PATH, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.shadow = checkpoint["ema"]
        start_epoch = checkpoint["epoch"]
        train_losses = checkpoint.get("train_losses", [])
        train_losses_ema = checkpoint.get("train_losses_ema", [])
        test_epochs = checkpoint.get("test_epochs", [])
        test_losses_raw = checkpoint.get("test_losses_raw", [])
        test_losses_ema = checkpoint.get("test_losses_ema", [])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        # Restore the normalization params so test-condition encoding stays consistent.
        if "train_min" in checkpoint and "train_max" in checkpoint:
            train_dataset.min_vals = checkpoint["train_min"]
            train_dataset.max_vals = checkpoint["train_max"]
        print(f"[{datetime.now()}] Resume at epoch {start_epoch + 1}, "
              f"loaded {len(train_losses)} train losses, {len(test_epochs)} test records.")
    else:
        print(f"[{datetime.now()}] No checkpoint found, training from scratch.")

    current_epoch = start_epoch

    def save_checkpoint(path, epoch):
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.shadow,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "lr_init": LR,
            "warmup_epochs": WARMUP_EPOCHS,
            "train_losses": train_losses,
            "train_losses_ema": train_losses_ema,
            "test_epochs": test_epochs,
            "test_losses_raw": test_losses_raw,
            "test_losses_ema": test_losses_ema,
            "train_min": train_dataset.min_vals,
            "train_max": train_dataset.max_vals,
        }, path)

    def save_on_interrupt(signum, frame):
        nonlocal current_epoch
        path = os.path.join(CHECKPOINT_DIR, f"ddpm_512_epoch_{current_epoch + 1}_interrupted.pth")
        save_checkpoint(path, current_epoch + 1)
        print(f"\n[{datetime.now()}] Emergency checkpoint saved: {path}")
        sys.exit(0)

    signal.signal(signal.SIGTERM, save_on_interrupt)
    signal.signal(signal.SIGINT, save_on_interrupt)

    # ------------------------------------------------------------------ training loop
    for epoch in range(start_epoch, EPOCHS):
        current_epoch = epoch
        model.train()
        train_loss_epoch = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        optimizer.zero_grad()

        for step, (images, conditions) in enumerate(pbar):
            images = images.to(device)
            conditions = conditions.to(device)

            # Classifier-free guidance: randomly replace conditions with the null token.
            mask = torch.bernoulli(torch.zeros(conditions.shape[0]) + (1 - CFG_DROP_PROB)).to(device)
            mask = mask.unsqueeze(1)
            null_cond_batch = model.null_condition.unsqueeze(0).expand(conditions.shape[0], -1)
            conditions = conditions * mask + null_cond_batch * (1 - mask)

            t = torch.randint(0, TIMESTEPS, (images.shape[0],), device=device).long()

            with torch.cuda.amp.autocast():
                x_t, noise = forward_diffusion_sample(
                    images, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod
                )
                noise_pred = model(x_t, t, conditions)
                loss = loss_fn(noise_pred, noise) / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM_STEPS == 0 or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update()

            train_loss_epoch += loss.item() * GRAD_ACCUM_STEPS
            pbar.set_postfix({"Loss": f"{loss.item() * GRAD_ACCUM_STEPS:.4f}"})

        avg_train_loss = train_loss_epoch / len(train_loader)
        train_losses.append(avg_train_loss)
        if len(train_losses_ema) == 0:
            train_losses_ema.append(avg_train_loss)
        else:
            train_losses_ema.append(EMA_ALPHA * train_losses_ema[-1] + (1 - EMA_ALPHA) * avg_train_loss)

        if (epoch + 1) % TEST_EVAL_EVERY == 0 or epoch == 0:
            avg_test_loss = evaluate_test_loss(
                model, test_data, train_dataset.min_vals, train_dataset.max_vals, fixed_ts, loss_fn
            )
            test_epochs.append(epoch + 1)
            test_losses_raw.append(avg_test_loss)
            if len(test_losses_ema) == 0:
                test_losses_ema.append(avg_test_loss)
            else:
                test_losses_ema.append(EMA_ALPHA * test_losses_ema[-1] + (1 - EMA_ALPHA) * avg_test_loss)
            print(f"[{datetime.now()}] [Test] Epoch {epoch + 1} | Avg Test Loss: {avg_test_loss:.6f}")

        scheduler.step()

        if (epoch + 1) % 100 == 0 or (epoch + 1) == EPOCHS:
            save_path = os.path.join(CHECKPOINT_DIR, f"ddpm_512_epoch_{epoch + 1}.pth")
            save_checkpoint(save_path, epoch + 1)
            print(f"[{datetime.now()}] [*] Saved: {save_path}")

            # Loss-curve plot (Arial font, inward ticks, four-sided frame).
            fig, ax = plt.subplots(figsize=(10, 6))
            epochs_range = range(1, len(train_losses) + 1)
            ax.plot(epochs_range, train_losses, color="lightgray", alpha=0.4, linewidth=1,
                    label="Train (raw)")
            ax.plot(epochs_range, train_losses_ema, color="#2c3e50", linewidth=1.5,
                    label="Train (EMA)")
            if test_epochs:
                ax.scatter(test_epochs, test_losses_raw, color="#fe9f69", s=40, zorder=5,
                           alpha=0.6, label="Test (raw)")
                ax.plot(test_epochs, test_losses_ema, color="#fe9f69", linewidth=2,
                        linestyle="--", marker="o", markersize=5, label="Test (EMA)")
            ax.set_xlabel("Epoch", fontsize=18, fontweight="bold", labelpad=10)
            ax.set_ylabel("Loss (MSE)", fontsize=18, fontweight="bold", labelpad=10)
            ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.2,
                           labelsize=14)
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)
            ax.grid(False)
            ax.legend(fontsize=13, frameon=True, fancybox=False, edgecolor="black")
            plt.tight_layout()
            plt.savefig(os.path.join(CHECKPOINT_DIR, "loss_curve_with_test.png"),
                        dpi=500, bbox_inches="tight")
            plt.close()

    print(f"[{datetime.now()}] Training completed!")


if __name__ == "__main__":
    main()
