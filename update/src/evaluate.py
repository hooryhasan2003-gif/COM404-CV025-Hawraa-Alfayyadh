"""Step 4 – evaluate the three pipelines on the official TEST split and make all figures/tables.

Outputs (results/):
  tables/main_results.csv     accuracy, macro-F1, dimension, k for raw / PCA / PCA+LDA
  tables/per_class.csv        per-species accuracy of the best pipeline
  tables/top_confusions.csv   most frequent (true -> predicted) mistakes
  figures/explained_variance.png, tsne.png, confusion_matrix.png, pca_dim_study.png, failures.png
  metrics.json                all numbers used in the report
"""
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import Normalizer

SEED = 42
NAMES = {"baseline": "Raw CNN features (2048-D)", "pca": "PCA (50-D)", "pca_lda": "PCA 50 + LDA (19-D)"}
FIG, TAB = "results/figures", "results/tables"


def short(name):
    return name.replace("_", " ")


def update_readme(rows, n_species, n_test, evr50, path="README.md"):
    """Write the main results table between the RESULTS markers of the README."""
    lines = [f"Test set: {n_species} species, {n_test} images (chance = {100 / n_species:.0f}%).", "",
             "| Features → k-NN | Dim. | k | Accuracy | Macro-F1 |", "|---|---|---|---|---|"]
    lines += [f"| {r['pipeline']} | {r['dimension']} | {r['k']} | {100 * r['accuracy']:.1f}% | {100 * r['macro_f1']:.1f}% |" for r in rows]
    lines += ["", f"50 PCA components keep {100 * evr50:.1f}% of the feature variance."]
    text = open(path, encoding="utf-8").read()
    start, end = text.index("<!-- RESULTS_START -->"), text.index("<!-- RESULTS_END -->")
    text = text[:start] + "<!-- RESULTS_START -->\n" + "\n".join(lines) + "\n" + text[end:]
    open(path, "w", encoding="utf-8").write(text)


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    d = np.load("features/cnn_features.npz", allow_pickle=True)
    X_tr, y_tr, X_te, y_te, paths = d["X_train"], d["y_train"], d["X_test"], d["y_test"], d["paths_test"]
    splits = pd.read_csv("data/splits.csv")
    species = splits.groupby("label")["species"].first().tolist()

    # ---------- 1) Test metrics of the three pipelines ----------
    rows, preds = [], {}
    for kind in NAMES:
        model = joblib.load(f"models/{kind}.joblib")
        t0 = time.perf_counter()
        pred = model.predict(X_te)
        ms = 1000 * (time.perf_counter() - t0) / len(X_te)
        dim = model[:-1].transform(X_te[:1]).shape[1]           # dimension that k-NN actually sees
        preds[kind] = pred
        rows.append({"pipeline": NAMES[kind], "dimension": dim, "k": model["knn"].n_neighbors,
                     "accuracy": accuracy_score(y_te, pred), "macro_f1": f1_score(y_te, pred, average="macro"),
                     "ms_per_image": ms})
    res = pd.DataFrame(rows)
    res.to_csv(f"{TAB}/main_results.csv", index=False, float_format="%.4f")
    print(res.to_string(index=False))

    best = "pca_lda"   # error analysis is done on the method of the brief (PCA + LDA + k-NN)
    pred = preds[best]

    # ---------- 2) Per-species accuracy and the most frequent confusions ----------
    per_class = pd.DataFrame({"species": species,
                              "accuracy": [np.mean(pred[y_te == c] == c) for c in range(len(species))],
                              "n_test": [int(np.sum(y_te == c)) for c in range(len(species))]})
    per_class.sort_values("accuracy").to_csv(f"{TAB}/per_class.csv", index=False, float_format="%.3f")
    cm = confusion_matrix(y_te, pred)
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], i, j) for i in range(len(species)) for j in range(len(species)) if off[i, j] > 0), reverse=True)[:10]
    conf = [{"true": species[i], "predicted": species[j], "count": int(n)} for n, i, j in pairs]
    pd.DataFrame(conf).to_csv(f"{TAB}/top_confusions.csv", index=False)

    # ---------- 3) Explained-variance curve (PCA on L2-normalised train features, as in the pipeline) ----------
    scaler = Normalizer().fit(X_tr)
    pca_full = PCA(random_state=SEED).fit(scaler.transform(X_tr))
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    evr50 = float(cum[49])
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(np.arange(1, len(cum) + 1), 100 * cum, c="#2a6fdb")
    ax.axvline(50, c="#e8833a", ls="--", lw=1)
    ax.annotate(f"50 components = {100 * evr50:.1f}%", (50, 100 * evr50), xytext=(80, 100 * evr50 - 15),
                arrowprops=dict(arrowstyle="->", lw=.8), fontsize=8)
    ax.set_xlabel("Number of principal components"); ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("PCA of ResNet-50 bird features (train set)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{FIG}/explained_variance.png", dpi=160); plt.close(fig)

    # ---------- 4) t-SNE coloured by species: raw features vs PCA+LDA space ----------
    lda_model = joblib.load("models/pca_lda.joblib")
    spaces = {"Raw CNN features (2048-D)": scaler.transform(X_te), "PCA 50 + LDA (19-D)": lda_model[:-1].transform(X_te)}
    colors = plt.cm.tab20(np.arange(len(species)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (title, Z) in zip(axes, spaces.items()):
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(Z)
        for c in range(len(species)):
            ax.scatter(*emb[y_te == c].T, s=7, color=colors[c], label=short(species[c]))
        ax.set_title(f"t-SNE · {title}"); ax.set_xticks([]); ax.set_yticks([])
    axes[1].legend(fontsize=6, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", markerscale=1.6)
    fig.tight_layout(); fig.savefig(f"{FIG}/tsne.png", dpi=160); plt.close(fig)

    # ---------- 5) Confusion matrix of the best pipeline ----------
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    cm_norm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(species)), [short(s) for s in species], rotation=90, fontsize=6)
    ax.set_yticks(range(len(species)), [short(s) for s in species], fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix · {NAMES[best]}")
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig(f"{FIG}/confusion_matrix.png", dpi=160); plt.close(fig)

    # ---------- 6) PCA-dimension study (cross-validation on train, from train.py) ----------
    study = pd.read_csv(f"{TAB}/pca_dim_study.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(study.pca_dim, 100 * study.pca_cv_acc, "-o", c="#2a6fdb", label="PCA → k-NN")
    ax.plot(study.pca_dim, 100 * study.pca_lda_cv_acc, "-s", c="#e8833a", label="PCA → LDA → k-NN")
    ax.set_xscale("log"); ax.set_xticks(study.pca_dim, study.pca_dim)
    ax.set_xlabel("PCA dimension"); ax.set_ylabel("5-fold CV accuracy (%)"); ax.legend(frameon=False)
    ax.set_title("Effect of the PCA dimension (train set, k = 5)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{FIG}/pca_dim_study.png", dpi=160); plt.close(fig)

    # ---------- 7) Failure examples ----------
    # one example per true species, so the figure shows different kinds of mistakes
    wrong, seen = [], set()
    for i in np.where(pred != y_te)[0]:
        if y_te[i] not in seen:
            wrong.append(i); seen.add(y_te[i])
    wrong = wrong[:8]
    img_root = "data/CUB_200_2011/images"
    if not os.path.isdir(img_root):        # demo mode: only cached features, no images downloaded
        print("Images not found -> skipping failures.png (run data/download_data.py to make it)")
        wrong = []
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong):
        ax.imshow(Image.open(os.path.join(img_root, paths[i])).convert("RGB"))
        ax.set_title(f"true: {short(species[y_te[i]])}\npred: {short(species[pred[i]])}", fontsize=7, color="#b3261e")
    fig.suptitle(f"Misclassified test images · {NAMES[best]}", fontsize=10)
    fig.tight_layout()
    if wrong:
        fig.savefig(f"{FIG}/failures.png", dpi=140)
    plt.close(fig)

    # ---------- 8) Are mistakes made inside the same bird group? (group = last word of the name, e.g. "Albatross")
    group = np.array([name.split("_")[-1] for name in species])
    err = pred != y_te
    same_group_errors = float(np.mean(group[pred[err]] == group[y_te[err]])) if err.any() else 0.0
    # what we would expect if mistakes were random: (other species in my group) / (other species)
    group_size = {g: int(np.sum(group == g)) for g in group}
    chance_group = float(np.mean([(group_size[group[t]] - 1) / (len(species) - 1) for t in y_te[err]])) if err.any() else 0.0

    # ---------- 9) Save every number for the report ----------
    out = {"n_species": len(species), "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
           "results": rows, "best": NAMES[best], "evr_50": evr50, "n_components_90": n90,
           "hardest": per_class.nsmallest(3, "accuracy").to_dict("records"),
           "easiest": per_class.nlargest(3, "accuracy").to_dict("records"),
           "top_confusions": conf[:3], "same_group_errors": same_group_errors, "same_group_chance": chance_group, "n_errors": int(err.sum()),
           "test_per_species": [int(per_class.n_test.min()), int(per_class.n_test.max())], "pca_dim_study": study.to_dict("records")}
    with open("results/metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    update_readme(rows, len(species), int(len(y_te)), evr50)
    print(f"Best: {NAMES[best]} | 50 PCs explain {100 * evr50:.1f}% | {n90} PCs for 90% | saved results/")


if __name__ == "__main__":
    main()
