import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BoneAgeDataset, get_transforms, load_labels, split_data
from src.model import BoneAgeModel
from src.utils import get_device, set_seed

KAGGLE_ROOT = "/kaggle/input/rsna-bone-age"


def parse_args():
    p = argparse.ArgumentParser(description="Train bone age model")
    p.add_argument("--csv", default=f"{KAGGLE_ROOT}/boneage-training-dataset.csv")
    p.add_argument("--img-dir", default=f"{KAGGLE_ROOT}/boneage-training-dataset/boneage-training-dataset")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--backbone", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Use only N images (quick debug run)")
    p.add_argument("--no-pretrained", action="store_true", help="Train from scratch (not recommended)")
    return p.parse_args()


def run_epoch(model, loader, optimizer, scaler, device, age_std, train: bool) -> float:
    model.train(train)
    loss_fn = nn.L1Loss()
    use_amp = device.type == "cuda"
    total_abs_err, n = 0.0, 0

    pbar = tqdm(loader, leave=False, desc="train" if train else "val  ")
    for x, male, y in pbar:
        x, male, y = x.to(device), male.to(device), y.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(x, male).float()
            loss = loss_fn(pred, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_abs_err += (pred.detach() - y).abs().sum().item()
        n += y.numel()
        pbar.set_postfix(mae_months=f"{total_abs_err / n * age_std:.2f}")

    return total_abs_err / n * age_std


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    df = load_labels(args.csv)
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=args.seed)
    train_df, val_df = split_data(df, args.val_frac, args.seed)
    # same split is used in evaluate.py
    val_df.to_csv(out_dir / "val_split.csv", index=False)

    age_mean, age_std = float(train_df["boneage"].mean()), float(train_df["boneage"].std())
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | age mean={age_mean:.1f} std={age_std:.1f} months")

    train_ds = BoneAgeDataset(train_df, args.img_dir, get_transforms(args.img_size, True), age_mean, age_std)
    val_ds = BoneAgeDataset(val_df, args.img_dir, get_transforms(args.img_size, False), age_mean, age_std)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                          pin_memory=pin, drop_last=True)
    val_dl = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = BoneAgeModel(args.backbone, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best_mae, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        train_mae = run_epoch(model, train_dl, optimizer, scaler, device, age_std, train=True)
        val_mae = run_epoch(model, val_dl, None, None, device, age_std, train=False)
        scheduler.step()

        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        is_best = val_mae < best_mae
        print(f"Epoch {epoch:02d}/{args.epochs} | train MAE {train_mae:6.2f} | val MAE {val_mae:6.2f} months"
              + ("  <- best" if is_best else ""))

        if is_best:
            best_mae = val_mae
            torch.save({
                "model": model.state_dict(),
                "backbone": args.backbone,
                "img_size": args.img_size,
                "age_mean": age_mean,
                "age_std": age_std,
                "epoch": epoch,
                "val_mae": val_mae,
            }, out_dir / "best.pt")
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    with open(out_dir / "train_config.json", "w") as f:
        json.dump({**vars(args), "best_val_mae": best_mae}, f, indent=2)
    print(f"Best val MAE: {best_mae:.2f} months -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
