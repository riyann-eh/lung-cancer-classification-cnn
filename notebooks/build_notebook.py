"""
Creates notebooks/exploratory_analysis.ipynb from the cells below.

Keeping the notebook's source in a plain Python file makes it easy to review
and regenerate. Run from the project root:

    python notebooks/build_notebook.py
    python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb
"""

from pathlib import Path

import nbformat as nbf

cells = [
    ("md", """# Exploratory Data Analysis: IQ-OTH/NCCD lung CT dataset

This notebook looks at the raw data before any model is trained:

1. How many images each class has
2. Image sizes and formats
3. What the slices look like
4. Brightness differences between classes
5. Duplicates and near-identical slices
6. Why the split must keep near-identical slices together (data leakage)

All numbers are computed from the files in `data/raw/`."""),
    ("code", """import sys, json
from pathlib import Path
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from config import config as cfg
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, cv2
from src import data_loader as dl
sns.set_theme(style="whitegrid")"""),
    ("md", "## 1. Class counts\nThe folder names are the labels. Note the original spelling `Bengin cases`."),
    ("code", """raw = dl.build_image_table()
counts = raw["label"].value_counts().reindex(cfg.CLASS_NAMES)
print(counts, "\\nTotal:", len(raw))
ax = counts.plot.bar(color=["#4C9AFF", "#E07B1A", "#2E7D32"], figsize=(6, 3.5), rot=0)
ax.set_ylabel("Images"); ax.set_title("Images per class (raw dataset)")
for i, v in enumerate(counts): ax.text(i, v + 5, str(v), ha="center")
plt.show()"""),
    ("md", "The classes are **imbalanced**: Benign has about one fifth as many images as Malignant. This is why training uses class weights and why we report per-class recall, not only accuracy."),
    ("md", "## 2. Image sizes"),
    ("code", """sizes = raw.groupby(["label", "width", "height"]).size().rename("images").reset_index()
sizes"""),
    ("md", "Almost all images are 512 x 512. The other sizes occur only in Malignant and Normal. A model could learn \"wide image means Malignant\" as a shortcut, so preprocessing pads every image to a square instead of stretching it."),
    ("md", "## 3. Example slices"),
    ("code", """fig, axes = plt.subplots(3, 4, figsize=(12, 9))
for row, name in zip(axes, cfg.CLASS_NAMES):
    sample = raw[raw["label"] == name].sample(4, random_state=1)
    for axis, path in zip(row, sample["path"]):
        axis.imshow(cv2.imread(str(cfg.PROJECT_ROOT / path), cv2.IMREAD_GRAYSCALE), cmap="gray")
        axis.set_title(f"{name}: {Path(path).name}", fontsize=9); axis.axis("off")
plt.tight_layout(); plt.show()"""),
    ("md", "## 4. Brightness per class\nMean pixel value of each image (0 = black, 255 = white)."),
    ("code", """raw["mean_brightness"] = [cv2.imread(str(cfg.PROJECT_ROOT / p), cv2.IMREAD_GRAYSCALE).mean() for p in raw["path"]]
plt.figure(figsize=(7, 3.5))
sns.kdeplot(data=raw, x="mean_brightness", hue="label", common_norm=False, fill=True, alpha=0.3)
plt.title("Distribution of mean image brightness"); plt.show()
raw.groupby("label")["mean_brightness"].describe().round(1)"""),
    ("md", "If the classes differed strongly in overall brightness, a model could use brightness instead of anatomy. Contrast augmentation during training reduces reliance on this cue."),
    ("md", "## 5. Duplicates and near-identical slices"),
    ("code", """duplicate_files = raw.duplicated("md5", keep="first").sum()
print("Byte-identical duplicate files:", duplicate_files)

thumbs = np.stack([dl.make_thumbnail(cfg.PROJECT_ROOT / p) for p in raw["path"]])
distance = dl.pairwise_thumbnail_distance(thumbs)
np.fill_diagonal(distance, np.inf)
nearest = distance.min(axis=1)
plt.figure(figsize=(7, 3.5))
plt.hist(nearest, bins=60, color="#1f4e8c")
plt.axvline(cfg.SIMILARITY_THRESHOLD, color="red", linestyle="--", label=f"threshold {cfg.SIMILARITY_THRESHOLD}")
plt.xlabel("Distance to the most similar other image (32x32 thumbnails)"); plt.ylabel("Images"); plt.legend()
plt.title("Most images have an almost identical neighbour"); plt.show()
print(f"Images with a near-identical neighbour (< {cfg.SIMILARITY_THRESHOLD}): {(nearest < cfg.SIMILARITY_THRESHOLD).mean():.1%}")"""),
    ("code", """excluded = pd.read_csv(cfg.EXCLUDED_CSV)
print(excluded["reason"].str.split(":").str[0].str.replace(r" of .*", "", regex=True).value_counts())
excluded[excluded["reason"].str.startswith("near-identical")][["filename", "label", "reason"]]"""),
    ("md", "These slices appear under **two different labels** (Benign and Normal) although they are practically the same image, so they were excluded."),
    ("md", "## 6. Grouped split vs random split"),
    ("code", """summary = json.loads(cfg.SPLIT_SUMMARY_JSON.read_text())
split_counts = pd.DataFrame(summary["counts"]).T
display(split_counts.assign(Total=split_counts.sum(axis=1)))
(split_counts.div(split_counts.sum(axis=1), axis=0) * 100).round(1)"""),
    ("code", """from sklearn.model_selection import train_test_split
used = dl.load_splits()
t = np.stack([dl.make_thumbnail(cfg.PROJECT_ROOT / p) for p in used["path"]])
d = dl.pairwise_thumbnail_distance(t)
train_mask, test_mask = (used["split"] == "train").to_numpy(), (used["split"] == "test").to_numpy()
grouped = d[np.ix_(test_mask, train_mask)].min(axis=1)
rand_train, rand_test = train_test_split(np.arange(len(used)), test_size=test_mask.sum(),
                                         stratify=used["label_index"], random_state=cfg.RANDOM_SEED)
random_split = d[np.ix_(rand_test, rand_train)].min(axis=1)

plt.figure(figsize=(7, 3.5))
plt.hist(random_split, bins=40, alpha=0.6, label="random split", color="#E07B1A")
plt.hist(grouped, bins=40, alpha=0.6, label="grouped split (used)", color="#1f4e8c")
plt.axvline(cfg.SIMILARITY_THRESHOLD, color="red", linestyle="--")
plt.xlabel("Distance from each test image to its closest training image"); plt.legend(); plt.show()
print("Test images with a near-copy in training - random split:", int((random_split < cfg.SIMILARITY_THRESHOLD).sum()),
      "| grouped split:", int((grouped < cfg.SIMILARITY_THRESHOLD).sum()), "of", test_mask.sum())"""),
    ("md", """## Conclusions

- 1,097 images in three imbalanced classes; Benign is the smallest.
- Image sizes differ only in two classes, so images are padded (not stretched) to a square.
- 43 files are exact duplicates and 10 images carry conflicting labels; they are excluded.
- Most slices have an almost identical neighbour. A random split would place near-copies of almost every test image in the training set. The grouped split removes this leakage, so its test results are lower but more honest."""),
]

notebook = nbf.v4.new_notebook()
notebook.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                  for kind, src in cells]
notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
output = Path(__file__).with_name("exploratory_analysis.ipynb")
nbf.write(notebook, output)
print(f"Wrote {output}")
