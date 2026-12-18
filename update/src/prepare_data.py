"""Step 1 – select the 20 bird species and keep the official train/test split.

Output:
  data/splits.csv                  one row per image: path, label (0-19), species, split
  results/figures/samples.png      50 example images (first look at the data)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = "data/CUB_200_2011"
N_SPECIES = 20          # the brief asks for 20 species: we take classes 001-020 of CUB


def load_split(root=ROOT, n_species=N_SPECIES):
    read = lambda f, cols: pd.read_csv(os.path.join(root, f), sep=" ", names=cols)
    df = (read("images.txt", ["img_id", "path"])
          .merge(read("image_class_labels.txt", ["img_id", "label"]), on="img_id")
          .merge(read("train_test_split.txt", ["img_id", "is_train"]), on="img_id"))
    df["label"] = df["label"] - 1                                   # 1..200  ->  0..199
    df = df[df["label"] < n_species].copy()                         # keep the first 20 species
    df["species"] = df["path"].str.split("/").str[0].str.split(".").str[1]   # "001.Black_footed_Albatross/.." -> name
    df["split"] = df["is_train"].map({1: "train", 0: "test"})       # official CUB split, no images moved
    return df[["img_id", "path", "label", "species", "split"]].reset_index(drop=True)


def save_samples(df, out_path, n=50, seed=42):
    sample = df.sample(n, random_state=seed)
    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for ax, (_, row) in zip(axes.ravel(), sample.iterrows()):
        ax.imshow(Image.open(os.path.join(ROOT, "images", row["path"])).convert("RGB"))
        ax.set_title(row["species"].replace("_", " ")[:18], fontsize=6)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    df = load_split()
    df.to_csv("data/splits.csv", index=False)
    os.makedirs("results/figures", exist_ok=True)
    save_samples(df, "results/figures/samples.png")
    counts = df.groupby("split").size()
    print(f"{df['label'].nunique()} species | train={counts['train']} | test={counts['test']} images")
    print("Saved data/splits.csv and results/figures/samples.png")


if __name__ == "__main__":
    main()
