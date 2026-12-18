"""Step 2 – extract 2048-D features with a pretrained ResNet-50 (no fine-tuning).

The final classification layer (fc) is replaced by an identity, so the network outputs the
global-average-pooled activations of its last convolutional block: one 2048-D vector per image.
Output: features/cnn_features.npz  (X_train, y_train, X_test, y_test, paths_test)
"""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = "data/CUB_200_2011/images"
SEED = 42

# Same pre-processing the network saw during ImageNet training.
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class BirdImages(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(ROOT, row["path"])).convert("RGB")
        return TRANSFORM(img), int(row["label"])


def build_extractor():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)  # ImageNet-pretrained weights
    model.fc = torch.nn.Identity()                                          # drop the 1000-class layer -> 2048-D output
    return model.eval()


@torch.no_grad()
def extract(model, df, device, batch_size=32):
    loader = DataLoader(BirdImages(df), batch_size=batch_size, shuffle=False, num_workers=2)
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        feats.append(model(x.to(device)).cpu())
        labels.append(y)
        print(f"  batch {i + 1}/{len(loader)}", end="\r")
    print()
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def main():
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv("data/splits.csv")
    model = build_extractor().to(device)
    print("device:", device)

    print("Extracting train features ...")
    X_train, y_train = extract(model, df[df.split == "train"], device)
    print("Extracting test features ...")
    X_test, y_test = extract(model, df[df.split == "test"], device)

    os.makedirs("features", exist_ok=True)
    np.savez("features/cnn_features.npz", X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
             paths_test=df[df.split == "test"]["path"].to_numpy())
    print("Saved features/cnn_features.npz", X_train.shape, X_test.shape)


if __name__ == "__main__":
    main()
