# Lung Cancer Classification Using Convolutional Neural Networks

An academic deep learning project that classifies lung CT slice images into the three categories of the IQ-OTH/NCCD dataset (**Benign**, **Malignant**, **Normal**). It compares a CNN trained from scratch with MobileNetV2 transfer learning, explains predictions with Grad-CAM, and provides a Streamlit web app.

> **Academic disclaimer.** This is a student machine learning experiment. It is not a medical device, has not been clinically validated, and must not be used to diagnose, screen or treat anyone. Its outputs are dataset categories predicted by a model trained on a small public dataset, not diagnoses.

---

## What is inside

| Part | Where |
|---|---|
| Leakage-aware data cleaning and splitting | `src/data_loader.py` |
| Preprocessing and augmentation (tf.data) | `src/preprocessing.py` |
| Model A: custom CNN (0.42 M parameters) | `src/model_cnn.py` |
| Model B: MobileNetV2 transfer learning (2.26 M parameters) | `src/model_transfer.py` |
| Training with early stopping, checkpoints, LR reduction | `src/train.py` |
| Test-set evaluation and comparison | `src/evaluate.py` |
| Grad-CAM | `src/gradcam.py` |
| Single-image prediction with upload validation | `src/predict.py` |
| Random vs grouped split experiment | `src/leakage_experiment.py` |
| Streamlit app (Dashboard, Classification, Performance, About) | `app.py` |
| Settings and paths | `config/config.py` |
| Exploratory analysis notebook | `notebooks/exploratory_analysis.ipynb` |
| Automated tests | `tests/` |
| Learning documentation | `docs/` |

## Project structure

```
app.py                     Streamlit application
requirements.txt           exact package versions
pytest.ini                 test settings
.streamlit/config.toml     app theme (dark navy, blue accent) and upload limit
config/config.py           all paths and hyperparameters
data/raw/                  downloaded dataset (not modified)
data/processed/            splits.csv, excluded_images.csv, split_summary.json
notebooks/                 exploratory analysis (+ the script that builds it)
complete_pipeline/         ONE self-contained notebook with the entire pipeline,
                           new_images/ (drop your own images here), notebook_outputs/
src/                       all project code
models/                    trained .keras models
outputs/graphs/            training/validation accuracy and loss curves
outputs/confusion_matrices/ test-set confusion matrices
outputs/evaluation/        metrics, reports, predictions, comparison, training logs
outputs/gradcam/           Grad-CAM example figures
docs/                      educational documentation
tests/                     pytest tests
```

Why this structure: code (`src/`), settings (`config/`), data (`data/`), trained artefacts (`models/`, `outputs/`) and documentation (`docs/`) are kept separate, so each can be changed or regenerated without touching the others. The app only reads `models/` and `outputs/`, which guarantees it shows real results.

## Requirements

- Windows 10/11 (also works on Linux/macOS with adjusted commands), Python 3.10-3.12 (tested with 3.11.9)
- About 3 GB free disk space for the environment, 350 MB for data and models
- CPU only. TensorFlow 2.11+ does not support GPUs on native Windows; all training here was done on the CPU.

## Setup (Windows PowerShell)

Run from the project folder. The cache lines keep downloads on the project drive instead of C:.

```powershell
python -m venv .venv
$env:PIP_CACHE_DIR = "$PWD\.cache\pip"; $env:TMP = "$PWD\.cache\tmp"; $env:TEMP = $env:TMP
New-Item -ItemType Directory -Force $env:TMP | Out-Null
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

## Get the dataset

See `docs/DATASET_GUIDE.md` for details and the checksum.

```powershell
$url = "https://data.mendeley.com/public-files/datasets/bhmdr45bh2/files/baa324b0-8484-4186-ab49-b3de8cd5492b/file_downloaded"
Invoke-WebRequest -Uri $url -OutFile "data\raw\IQ-OTHNCCD.zip" -UseBasicParsing
Expand-Archive -Path "data\raw\IQ-OTHNCCD.zip" -DestinationPath "data\raw"
```

## Run the pipeline

```powershell
python -m src.data_loader          # clean + split            (about 1 minute)
python -m src.train                # train both models        (CPU; see training_info JSON files for real times)
python -m src.evaluate             # test-set metrics + confusion matrices + comparison
python -m src.gradcam              # Grad-CAM example figures
python -m src.leakage_experiment   # optional: random vs grouped split (about 5 minutes)
streamlit run app.py               # open http://localhost:8501
```

Other useful commands:

```powershell
python -m src.train --model cnn --epochs 2                       # quick smoke test
python -m src.predict --model mobilenetv2 --image "path\to\slice.jpg" --save-overlay overlay.png
python -m pytest                                                 # run the tests
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/exploratory_analysis.ipynb
```

## Complete pipeline in one notebook

`complete_pipeline/lung_ct_complete_pipeline.ipynb` runs everything in one place and can be read from top to bottom: loading, cleaning, leakage-safe splitting, preprocessing, both models, training, evaluation, comparison, Grad-CAM and predictions on your own images. It does not import `src/`; all its code is inside the notebook.

- To test your own images, copy PNG/JPG files into `complete_pipeline/new_images/` and run the last section (section 11), or set `EXTRA_IMAGE_PATH`.
- `RETRAIN = False` reuses the models the notebook already saved in `complete_pipeline/notebook_outputs/`; `RETRAIN = True` trains again (about 25 minutes on the CPU).
- The saved copy has been executed from start to end with no errors, so all outputs are visible without running it.

## Results

All results come from actual runs on this machine (CPU only) and are stored in `outputs/evaluation/`. The full interpretation is in `docs/PROJECT_OVERVIEW.md`, section 8, and the app's **Model Performance** page shows them.

| Test set (149 images) | Custom CNN | MobileNetV2 |
|---|---|---|
| Accuracy | 65.8% | 63.1% |
| Macro F1 | 0.526 | 0.511 |
| Malignant recall | 100% (0 of 78 missed) | 87.2% (10 missed) |
| Normal recall | 17.5% | 36.8% |
| Training time (CPU) | 25.5 min | 4.9 min |

Neither model is clearly better; differences are within the run-to-run variation. A leakage experiment with the same model gave 72.7% accuracy with a random image split versus 45.3% with the grouped split used here.

## Documentation

| Document | Contents |
|---|---|
| `docs/PROJECT_OVERVIEW.md` | problem, objectives, architecture, workflow, results, limitations |
| `docs/DATASET_GUIDE.md` | source, licence, download, structure, cleaning, leakage control |
| `docs/CODE_EXPLANATION.md` | every source file explained, with code snippets |
| `docs/ML_CONCEPTS.md` | machine learning fundamentals with examples |
| `docs/CNN_DEEP_DIVE.md` | CNNs from scratch, and our architecture layer by layer |
| `docs/GRADCAM_EXPLANATION.md` | Grad-CAM theory, maths and implementation |
| `docs/VIVA_QUESTIONS.md` | 100 viva questions with answers, including questions about the actual results |
| `docs/PRESENTATION_GUIDE.md` | 5-8 minute presentation plan and speaking script |
| `docs/TROUBLESHOOTING.md` | common errors and fixes |
| `docs/GLOSSARY.md` | definitions of technical terms |

## Dataset citation

Alyasriy, H., & AL-Huseiny, M. (2023). *The IQ-OTH/NCCD lung cancer dataset* (Version 4) [Data set]. Mendeley Data. https://doi.org/10.17632/bhmdr45bh2.4. Licensed under CC BY 4.0.

Grad-CAM: R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017.
MobileNetV2: M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
