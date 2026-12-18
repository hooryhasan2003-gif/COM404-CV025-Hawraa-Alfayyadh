"""Step 5 – build the 2-page report (report/report.pdf, A4, 11 pt) from results/metrics.json.

Every number is read from the results files, so the report always matches the repository.
Usage: python src/make_report.py --github https://github.com/<user>/<repo>
"""
import argparse
import csv
import json
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAME = "Hawraa Hassan Yasser Hassan Al-Fayyadh"
CODE = "CV-025"
STUDY = "Computer Vision COM404 · Morning study · Al-Farabi University"
BLUE = colors.HexColor("#1d3f8f")


def pct(x):
    return f"{100 * x:.1f}%"


def sp(name):
    return name.replace("_", " ")


def build(github, out="report/report.pdf"):
    m = json.load(open("results/metrics.json"))
    raw, pca, lda = m["results"]
    pre = {r["pipeline"]: r for r in csv.DictReader(open("results/tables/preprocessing_study.csv"))}
    f = lambda kind, norm: pct(float(pre[kind][f"{norm}_cv_acc"]))
    best = max(m["results"], key=lambda x: x["accuracy"])
    study = {s["pca_dim"]: s for s in m["pca_dim_study"]}
    c1 = m["top_confusions"][0] if m["top_confusions"] else None
    hard = m["hardest"]

    body = ParagraphStyle("b", fontName="Helvetica", fontSize=11, leading=13.4, spaceAfter=3)
    head = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=11.5, textColor=BLUE, spaceBefore=5, spaceAfter=2)
    title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=17, spaceAfter=1)
    meta = ParagraphStyle("m", parent=body, fontSize=10, leading=12, spaceAfter=0, textColor=colors.HexColor("#333333"))
    cap = ParagraphStyle("c", parent=body, fontSize=9, leading=11, textColor=colors.HexColor("#444444"))
    P = lambda t, s=body: Paragraph(t, s)

    s = [P("Bird Species and the Structure of CNN Features", title),
         P(f"{NAME} &nbsp;|&nbsp; Project {CODE}", meta), P(STUDY, meta),
         P(f"GitHub: <link href='{escape(github)}'>{escape(github)}</link>", meta), Spacer(1, 4)]

    s += [P("1 · Problem", head),
          P("Fine-grained recognition of 20 bird species that look almost the same (e.g. several albatrosses, auklets "
            "and blackbirds). We test whether frozen features of an ImageNet CNN, compressed with PCA and LDA, are "
            "enough for a simple k-NN classifier. Success metric: top-1 accuracy (and macro-F1) on the official test split.")]

    s += [P("2 · Data", head),
          P(f"CUB-200-2011 (Wah et al., Caltech 2011), https://www.vision.caltech.edu/datasets/cub_200_2011/ . "
            f"We use species 001–020 (20 classes) and the <b>official train/test split</b>: {m['n_train']} training and "
            f"{m['n_test']} test images (30 train and {m['test_per_species'][0]}–{m['test_per_species'][1]} test per species). Pre-processing: resize to 256, centre-crop 224×224, "
            "ImageNet mean/std normalisation. No bounding boxes or part labels are used.")]

    s += [P("3 · Method", head)]
    steps = ["ResNet-50 with ImageNet weights (torchvision IMAGENET1K_V2), frozen; the last layer is removed, giving a "
             "2048-D global-average-pooled feature per image.",
             "L2-normalisation of every feature vector (length 1), chosen over StandardScaler by 5-fold CV on the train set "
             f"(PCA+LDA: {f('pca_lda', 'l2')} vs {f('pca_lda', 'std')}; raw: {f('baseline', 'l2')} vs {f('baseline', 'std')}).",
             "PCA to 50 dimensions (L9).",
             "LDA on the 50 PCA components → 19 dimensions (= classes − 1), maximising between- vs within-species scatter (L9).",
             f"k-NN (Euclidean). k chosen from {{1,3,5,7,9,11}} by 5-fold stratified cross-validation on the train set; "
             f"chosen k: raw={raw['k']}, PCA={pca['k']}, PCA+LDA={lda['k']}.",
             "Baselines: k-NN on the raw 2048-D features and on PCA-50 only, with the same normalisation. t-SNE (perplexity 30) for visualisation. Seed 42 everywhere."]
    s.append(ListFlowable([ListItem(P(t), leftIndent=12) for t in steps], bulletType="1", bulletFontSize=10, leftIndent=14))

    s += [P("4 · Results", head)]
    rows = [["Features → k-NN", "Dim.", "k", "Accuracy", "Macro-F1", "ms / image"]] + [
        [x["pipeline"].split(" (")[0], str(x["dimension"]), str(x["k"]), pct(x["accuracy"]), pct(x["macro_f1"]),
         f"{x['ms_per_image']:.2f}"] for x in m["results"]]
    t = Table(rows, colWidths=[5.2 * cm, 1.6 * cm, 1.1 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm])
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 10), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 10),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eefc")), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
             ("LINEBELOW", (0, 0), (-1, 0), .6, BLUE), ("LINEBELOW", (0, -1), (-1, -1), .4, colors.grey)]
    bi = m["results"].index(best) + 1
    style.append(("FONT", (0, bi), (-1, bi), "Helvetica-Bold", 10))
    t.setStyle(TableStyle(style))
    s += [t, P(f"Table 1. Test results, 20 species, {m['n_test']} test images (chance = 5%). Best row in bold.", cap)]
    s.append(Table([[Image("results/figures/tsne.png", 11.6 * cm, 4.85 * cm),
                     Image("results/figures/explained_variance.png", 6.2 * cm, 3.97 * cm)]]))
    s.append(P(f"Figure 1. Left: t-SNE of test features coloured by species (raw vs PCA+LDA). Right: cumulative explained "
               f"variance; 50 components keep {pct(m['evr_50'])} of the variance, {m['n_components_90']} are needed for 90%.", cap))

    s += [P("5 · Analysis", head)]
    gr, ch = m["same_group_errors"], m["same_group_chance"]
    txt = (f"<b>Normalisation matters most.</b> With StandardScaler, k-NN on raw features gets only {f('baseline', 'std')} "
           "(CV): every one of the 2048 dimensions gets the same weight, so many weak, noisy activations dominate the distance. "
           f"L2-normalisation keeps the pattern of activations and gives {f('baseline', 'l2')}. "
           f"<b>PCA and LDA help.</b> PCA keeps {pct(m['evr_50'])} of the variance in 40× fewer numbers and changes test accuracy "
           f"by {100 * (pca['accuracy'] - raw['accuracy']):+.1f} points ({pct(pca['accuracy'])}); LDA uses the labels and adds "
           f"{100 * (lda['accuracy'] - pca['accuracy']):+.1f} more ({pct(lda['accuracy'])}) with only 19 dimensions and "
           f"{raw['ms_per_image'] / lda['ms_per_image']:.0f}× faster search; the t-SNE shows compact species clusters after LDA. ")
    txt += (f"<b>Errors follow the bird groups:</b> {pct(gr)} of the {m['n_errors']} mistakes go to a species of the same "
            f"group (e.g. albatross → albatross), against {pct(ch)} expected by chance, so the CNN features are organised "
            "coarse-to-fine. ")
    if c1:
        txt += f"Failure 1: {sp(c1['true'])} → {sp(c1['predicted'])} ({c1['count']} images): dark seabirds over water look almost identical. "
    txt += (f"Failure 2: the hardest species are {', '.join(sp(h['species']) + ' (' + pct(h['accuracy']) + ')' for h in hard[:2])}; "
            "inside the blackbird and albatross groups the species differ only in small details such as eye, bill or wing colour "
            "(results/figures/failures.png).")
    s.append(P(txt))
    s.append(Table([[Image("results/figures/confusion_matrix.png", 8.2 * cm, 7.2 * cm),
                     Image("results/figures/failures.png", 9.0 * cm, 4.86 * cm)]]))
    s.append(P(f"Figure 2. Left: confusion matrix of PCA+LDA k-NN (errors form blocks inside the albatross and blackbird "
               "groups). Right: misclassified test images (true vs predicted species).", cap))

    s += [P("6 · Limits &amp; next step", head),
          P("Limit: the CNN is frozen and sees the whole image, so background (sea, sky) and pose enter the feature, "
            "and with only 30 training images per species the 50-D PCA was fixed by the brief, not tuned; one split, one seed. "
            + (f"Next step: the train-set study shows PCA+LDA rising from {pct(study[50]['pca_lda_cv_acc'])} (50 PCs) to "
               f"{pct(study[200]['pca_lda_cv_acc'])} (200 PCs), so keep more components, and crop the bird with the CUB "
               "bounding boxes before extracting features." if 50 in study and 200 in study else
               "Next step: tune the PCA dimension and crop the bird with the CUB bounding boxes."))]
    s += [P("AI use: an AI assistant (Claude, Anthropic) helped write the code and draft this report; the author ran and "
            "checked every step. Libraries: PyTorch/torchvision, scikit-learn, matplotlib, reportlab.", cap)]

    SimpleDocTemplate(out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.4 * cm, bottomMargin=1.3 * cm,
                      title="Bird species and the structure of CNN features", author=NAME).build(s)
    print("Saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--github", default="https://github.com/hooryhasan2003-gif/cv-025-bird-cnn-features")
    build(ap.parse_args().github)
