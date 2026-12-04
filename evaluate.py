import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BoneAgeDataset, get_transforms
from src.gradcam import GradCAM, overlay_cam
from src.utils import get_device, load_model

KAGGLE_ROOT = "/kaggle/input/rsna-bone-age"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/best.pt")
    p.add_argument("--val-csv", default="checkpoints/val_split.csv")
    p.add_argument("--img-dir", default=f"{KAGGLE_ROOT}/boneage-training-dataset/boneage-training-dataset")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-gradcam", type=int, default=8)
    return p.parse_args()


@torch.no_grad()
def predict_all(model, loader, device, age_mean, age_std):
    preds = []
    for x, male, _ in tqdm(loader, desc="predict"):
        preds.append(model(x.to(device), male.to(device)).float().cpu())
    return torch.cat(preds).numpy() * age_std + age_mean


def plot_results(df: pd.DataFrame, out_dir: Path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df["boneage"], df["pred"], s=8, alpha=0.4)
    lim = [0, max(df["boneage"].max(), df["pred"].max()) + 10]
    ax.plot(lim, lim, "r--", label="perfect prediction")
    ax.set(xlabel="True bone age (months)", ylabel="Predicted (months)", xlim=lim, ylim=lim,
           title="Predicted vs true bone age")
    ax.legend()
    fig.savefig(out_dir / "pred_vs_true.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["pred"] - df["boneage"], bins=50)
    ax.axvline(0, color="r", linestyle="--")
    ax.set(xlabel="Prediction error (months)", ylabel="Count", title="Error distribution")
    fig.savefig(out_dir / "error_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    df = df.assign(age_group=pd.cut(df["boneage"] / 12, bins=[0, 3, 6, 9, 12, 15, 20]))
    by_group = df.groupby("age_group", observed=True).apply(
        lambda g: (g["pred"] - g["boneage"]).abs().mean(), include_groups=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    by_group.plot.bar(ax=ax)
    ax.set(xlabel="True age group (years)", ylabel="MAE (months)", title="MAE by age group")
    fig.savefig(out_dir / "mae_by_age.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history_csv: Path, out_dir: Path):
    if not history_csv.exists():
        return
    h = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h["epoch"], h["train_mae"], label="train")
    ax.plot(h["epoch"], h["val_mae"], label="val")
    ax.set(xlabel="Epoch", ylabel="MAE (months)", title="Training curve")
    ax.legend()
    fig.savefig(out_dir / "training_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_grid(model, ckpt, df, img_dir, device, n, out_path):
    size, tf = ckpt["img_size"], get_transforms(ckpt["img_size"], train=False)
    cam_fn = GradCAM(model, model.gradcam_layer)
    rows = df.sample(n=min(n, len(df)), random_state=0)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(len(rows) / cols)), cols, figsize=(cols * 3.5, 4 * np.ceil(len(rows) / cols)))
    for ax, (_, r) in zip(np.atleast_1d(axes).flat, rows.iterrows()):
        img = Image.open(Path(img_dir) / f"{int(r['id'])}.png").convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        male = torch.tensor([[r["male"]]], dtype=torch.float32, device=device)
        cam, _ = cam_fn(x, male)
        ax.imshow(overlay_cam(img.resize((size, size)), cam[0]))
        ax.set_title(f"true {r['boneage']:.0f} | pred {r['pred']:.0f} mo", fontsize=9)
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt = load_model(args.ckpt, device)
    df = pd.read_csv(args.val_csv)
    ds = BoneAgeDataset(df, args.img_dir, get_transforms(ckpt["img_size"], False), ckpt["age_mean"], ckpt["age_std"])
    loader = DataLoader(ds, args.batch_size, shuffle=False, num_workers=2)

    df["pred"] = predict_all(model, loader, device, ckpt["age_mean"], ckpt["age_std"])
    df.to_csv(out_dir / "predictions.csv", index=False)

    metrics = {
        "MAE_months": float(mean_absolute_error(df["boneage"], df["pred"])),
        "RMSE_months": float(np.sqrt(mean_squared_error(df["boneage"], df["pred"]))),
        "R2": float(r2_score(df["boneage"], df["pred"])),
        "n_images": len(df),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    plot_results(df, out_dir)
    plot_history(Path(args.ckpt).parent / "history.csv", out_dir)
    save_gradcam_grid(model, ckpt, df, args.img_dir, device, args.n_gradcam, out_dir / "gradcam_examples.png")
    print(f"Plots saved to {out_dir}/")


if __name__ == "__main__":
    main()
