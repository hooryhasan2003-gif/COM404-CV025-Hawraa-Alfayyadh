# Bird Species and the Structure of CNN Features

**Student:** Hawraa Hassan Yasser Hassan Al-Fayyadh · **Project code:** CV-025 · **Course:** COM404 Computer Vision (Morning study), Al-Farabi University · **Lecturer:** Dr. Almuntadher Mahmood

## Problem
Fine-grained recognition of **20 bird species that look almost the same**. A pretrained CNN (ResNet-50) is used as a frozen feature extractor. The features are compressed with **PCA (50-D)** and then **LDA (19-D)** and classified with **k-NN**. We measure how much each step helps and look at the structure of the feature space with t-SNE.

## Data
- **Name:** CUB-200-2011 (Caltech-UCSD Birds), Wah et al., Caltech 2011
- **Link:** https://www.vision.caltech.edu/datasets/cub_200_2011/ (file: https://data.caltech.edu/records/65de6-vp158)
- **Size:** 11,788 images of 200 species (1.1 GB). We use **species 001–020**.
- **Split:** the **official** CUB train/test split (`train_test_split.txt`), about 30 train and 30 test images per species. k and the PCA dimension are chosen with 5-fold cross-validation on the train set only, so the test set is never used for any choice.
- The dataset is **not** stored in this repository. `data/download_data.py` downloads it.

## Quick demo (10 seconds, no download)
The extracted ResNet-50 features are included (`features/cnn_features.npz`, 9 MB), so the classifiers can be re-trained and evaluated without the dataset or a GPU:
```bash
pip install scikit-learn numpy pandas matplotlib joblib pillow
python src/train.py       # k chosen by 5-fold CV, PCA-dimension study
python src/evaluate.py    # test accuracy table, t-SNE, explained variance, confusion matrix
```

## How to run (full pipeline from a fresh clone)
From a fresh clone (Python 3.10+, GPU optional; on CPU feature extraction takes a few minutes):

```bash
git clone https://github.com/hooryhasan2003-gif/COM404-CV025-Hawraa-Alfayyadh.git
cd COM404-CV025-Hawraa-Alfayyadh
pip install -r requirements.txt
python data/download_data.py      # 1. download + extract CUB-200-2011 into data/
python src/prepare_data.py        # 2. select 20 species, official split -> data/splits.csv
python src/features.py            # 3. ResNet-50 (ImageNet) features -> features/cnn_features.npz
python src/train.py               # 4. raw / PCA / PCA+LDA k-NN, k chosen by 5-fold CV -> models/
python src/evaluate.py            # 5. test metrics, tables and figures -> results/
python src/make_report.py --github https://github.com/hooryhasan2003-gif/COM404-CV025-Hawraa-Alfayyadh   # 6. report/report.pdf
```
Or run everything with `bash run_all.sh`. On Google Colab, open `notebooks/run_on_colab.ipynb`.
All random seeds are fixed to 42, so the numbers can be reproduced.

## Repository structure
```
├── data/download_data.py     download script only (no images in the repo)
├── src/prepare_data.py       species selection + official split + 50 sample images
├── src/features.py           pretrained ResNet-50 feature extraction (2048-D)
├── features/cnn_features.npz  cached 2048-D features (train + test) for the quick demo
├── src/train.py              L2-normalise -> [PCA 50] -> [LDA 19] -> k-NN, CV for k, pre-processing and PCA-dimension studies
├── src/evaluate.py           test accuracy / macro-F1, t-SNE, explained variance, confusion matrix, failures
├── src/make_report.py        builds report/report.pdf from results/metrics.json
├── notebooks/run_on_colab.ipynb
├── results/figures, results/tables, results/metrics.json
└── report/report.pdf
```

## Results
<!-- RESULTS_START -->
Test set: 20 species, 515 images (chance = 5%).

| Features → k-NN | Dim. | k | Accuracy | Macro-F1 |
|---|---|---|---|---|
| Raw CNN features (2048-D) | 2048 | 9 | 77.3% | 76.6% |
| PCA (50-D) | 50 | 9 | 79.0% | 78.2% |
| PCA 50 + LDA (19-D) | 19 | 5 | 82.5% | 82.4% |

50 PCA components keep 77.4% of the feature variance.
<!-- RESULTS_END -->

![t-SNE](results/figures/tsne.png)

Other figures: [explained variance](results/figures/explained_variance.png) · [confusion matrix](results/figures/confusion_matrix.png) · [PCA dimension study](results/figures/pca_dim_study.png) · [failure examples](results/figures/failures.png) · [50 sample images](results/figures/samples.png)

## Report
[report/report.pdf](report/report.pdf)

## Sources and AI use
- Dataset: C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. *The Caltech-UCSD Birds-200-2011 Dataset*. Caltech, CNS-TR-2011-001, 2011.
- Model: K. He et al. *Deep Residual Learning for Image Recognition*, CVPR 2016. Pretrained weights from torchvision (`ResNet50_Weights.IMAGENET1K_V2`).
- Libraries: PyTorch, torchvision, scikit-learn (PCA, LDA, k-NN, t-SNE), matplotlib, reportlab.
- **AI assistance:** Claude (Anthropic) was used to help write the code and draft the README/report. I ran the code, checked the results and can explain every line.
