from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int, train: bool) -> T.Compose:
    if train:
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_labels(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["male"] = df["male"].astype(str).str.lower().isin(["true", "1"]).astype(float)
    return df


def split_data(df: pd.DataFrame, val_frac: float, seed: int):
    bins = pd.qcut(df["boneage"], q=10, labels=False, duplicates="drop")
    train_df, val_df = train_test_split(df, test_size=val_frac, random_state=seed, stratify=bins)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class BoneAgeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, transform, age_mean: float, age_std: float):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.age_mean = age_mean
        self.age_std = age_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.img_dir / f"{int(row['id'])}.png").convert("RGB")
        x = self.transform(img)
        male = torch.tensor([row["male"]], dtype=torch.float32)
        # normalized target
        y = torch.tensor((row["boneage"] - self.age_mean) / self.age_std, dtype=torch.float32)
        return x, male, y
