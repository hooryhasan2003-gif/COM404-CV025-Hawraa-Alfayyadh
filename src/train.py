"""Step 3 – train the three k-NN pipelines on the TRAIN features only.

  baseline : raw 2048-D CNN features          -> k-NN
  pca      : PCA to 50-D                       -> k-NN
  pca_lda  : PCA to 50-D, then LDA (19-D)      -> k-NN

Every pipeline starts with StandardScaler. k is chosen by 5-fold cross-validation on the training set,
so the test set is never used for any choice (no leakage).
Outputs: models/*.joblib, results/tables/cv_k.csv, results/tables/pca_dim_study.csv
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
PCA_DIM = 50
K_VALUES = [1, 3, 5, 7, 9, 11]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_pipeline(kind, pca_dim=PCA_DIM, k=5):
    steps = [("scale", StandardScaler())]
    if kind in ("pca", "pca_lda"):
        steps.append(("pca", PCA(n_components=pca_dim, random_state=SEED)))
    if kind == "pca_lda":
        steps.append(("lda", LinearDiscriminantAnalysis()))   # projects to (n_classes - 1) = 19 dimensions
    steps.append(("knn", KNeighborsClassifier(n_neighbors=k)))
    return Pipeline(steps)


def main():
    d = np.load("features/cnn_features.npz")
    X, y = d["X_train"], d["y_train"]
    os.makedirs("models", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)

    # 1) Choose k for each pipeline by cross-validation, then refit on all training data.
    rows = []
    for kind in ["baseline", "pca", "pca_lda"]:
        search = GridSearchCV(make_pipeline(kind), {"knn__n_neighbors": K_VALUES}, cv=CV, scoring="accuracy")
        search.fit(X, y)
        joblib.dump(search.best_estimator_, f"models/{kind}.joblib")
        for k, m, s in zip(K_VALUES, search.cv_results_["mean_test_score"], search.cv_results_["std_test_score"]):
            rows.append({"pipeline": kind, "k": k, "cv_acc": m, "cv_std": s})
        print(f"{kind:9s} best k={search.best_params_['knn__n_neighbors']}  CV accuracy={search.best_score_:.3f}")
    pd.DataFrame(rows).to_csv("results/tables/cv_k.csv", index=False, float_format="%.4f")

    # 2) Parameter study: how many PCA dimensions? (5-fold CV on train, k fixed to 5)
    rows = []
    for dim in [10, 20, 30, 50, 100, 200]:
        r = {"pca_dim": dim}
        for kind in ["pca", "pca_lda"]:
            r[f"{kind}_cv_acc"] = cross_val_score(make_pipeline(kind, dim, k=5), X, y, cv=CV).mean()
        rows.append(r)
        print(f"PCA dim {dim:3d}: PCA {r['pca_cv_acc']:.3f} | PCA+LDA {r['pca_lda_cv_acc']:.3f}")
    pd.DataFrame(rows).to_csv("results/tables/pca_dim_study.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
