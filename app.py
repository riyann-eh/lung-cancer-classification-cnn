"""
Streamlit web application for the lung CT classification project.

Start it from the project root with:

    streamlit run app.py

Pages (chosen in the sidebar):
    Dashboard            project overview and dataset information
    Image Classification upload a CT slice, get a prediction and a Grad-CAM map
    Model Performance    real test-set metrics, confusion matrices, training curves
    About                methodology, dataset source, limitations, disclaimer

The app only DISPLAYS results produced by src/train.py and src/evaluate.py.
It never invents numbers: if a result file is missing, it says so.
"""

import json

import pandas as pd
import streamlit as st

from config import config as cfg  # must come before TensorFlow imports

from src.gradcam import build_gradcam_model, colorize_heatmap  # noqa: E402
from src.predict import InvalidImageError, load_model, predict_with_explanation  # noqa: E402

st.set_page_config(page_title="Lung CT Classification with CNNs", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    h1, h2, h3 {letter-spacing: 0.2px;}
    .card {background: #13294B; border: 1px solid #23406B; border-radius: 10px;
           padding: 1rem 1.2rem; height: 100%;}
    .card h4 {margin: 0 0 0.4rem 0; color: #8CB8FF; font-size: 1rem;}
    .card p {margin: 0; color: #D5DEEA; font-size: 0.92rem;}
    .disclaimer {background: rgba(224, 123, 26, 0.12); border-left: 4px solid #E07B1A;
                 padding: 0.8rem 1rem; border-radius: 6px; color: #F4F7FB; font-size: 0.92rem;}
    .result {background: #13294B; border: 1px solid #4C9AFF; border-radius: 10px; padding: 1rem 1.2rem;}
    .result .label {color: #8CB8FF; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px;}
    .result .value {font-size: 1.8rem; font-weight: 600; color: #FFFFFF;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_json(path):
    """Return the parsed JSON file, or None if it does not exist yet."""
    return json.loads(path.read_text()) if path.exists() else None


def show_disclaimer() -> None:
    st.markdown(f'<div class="disclaimer"><b>Academic disclaimer.</b> {cfg.DISCLAIMER}</div>',
                unsafe_allow_html=True)


def card(title: str, text: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def trained_model_keys() -> list[str]:
    return [key for key, settings in cfg.MODELS.items() if settings["path"].exists()]


@st.cache_resource(show_spinner="Loading model...")
def get_model(model_key: str):
    """Load a model and its Grad-CAM helper once, then reuse them (cached)."""
    model = load_model(model_key)
    return model, build_gradcam_model(model, cfg.MODELS[model_key]["gradcam_layer"])


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
def page_dashboard() -> None:
    st.title("Lung Cancer Classification Using Convolutional Neural Networks")
    st.caption("BCA Data Science academic project - deep learning on lung CT slices")
    show_disclaimer()

    st.subheader("Project overview")
    st.write(
        "This project trains two convolutional neural networks to sort lung CT slice images into "
        "the three categories provided by the IQ-OTH/NCCD dataset: **Benign**, **Malignant** and "
        "**Normal**. It compares a CNN built from scratch with a pretrained MobileNetV2 "
        "(transfer learning), evaluates both on held-out test images, and uses Grad-CAM to show "
        "which image regions influenced each prediction."
    )

    summary = read_json(cfg.SPLIT_SUMMARY_JSON)
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images in dataset", summary["images_found"], border=True)
        c2.metric("Images used", summary["images_used"], border=True)
        c3.metric("Images excluded", summary["images_excluded"], border=True)
        c4.metric("Trained models", f"{len(trained_model_keys())} of {len(cfg.MODELS)}", border=True)

    st.subheader("Technology")
    cols = st.columns(4)
    with cols[0]:
        card("Convolutional Neural Network", "Learns image filters that detect edges, textures and "
             "shapes directly from pixels.")
    with cols[1]:
        card("Transfer learning", "Reuses MobileNetV2 features learned from 1.4 million ImageNet "
             "photos, then fine-tunes them on CT slices.")
    with cols[2]:
        card("Grad-CAM", "Uses gradients to highlight the regions that raised the score of the "
             "predicted class.")
    with cols[3]:
        card("Stack", "Python, TensorFlow/Keras, NumPy, Pandas, scikit-learn, OpenCV, Pillow, "
             "Matplotlib, Seaborn, Streamlit.")

    st.subheader("Dataset")
    st.write(f"**{cfg.DATASET_NAME}** ([Mendeley Data]({cfg.DATASET_URL})), licence {cfg.DATASET_LICENSE}. "
             "CT slices from 110 cases collected at two Iraqi hospitals in 2019; labels were assigned per "
             "case by oncologists and radiologists.")
    if summary:
        counts = pd.DataFrame(summary["counts"]).T
        counts.index = ["Training", "Validation", "Test"]
        counts["Total"] = counts.sum(axis=1)
        st.dataframe(counts, width="content")
        st.caption(
            f"{summary['excluded_by_reason']['exact_duplicate']} exact duplicate files and "
            f"{summary['excluded_by_reason']['label_conflict']} images that were near-identical to an image "
            "with a different label were excluded. Near-identical images were kept in the same split "
            f"({summary['similarity_groups']} similarity groups) to prevent data leakage."
        )
    else:
        st.info("Split information not found. Run `python -m src.data_loader`.")

    st.subheader("Workflow")
    st.markdown(
        "1. **Data preparation** - list images, remove duplicates, group near-identical slices, "
        "split into training / validation / test.\n"
        "2. **Preprocessing** - grayscale, resize with padding to 224 x 224, 3 channels; "
        "augmentation for training images only.\n"
        "3. **Training** - custom CNN and MobileNetV2 with early stopping, checkpoints and "
        "learning-rate reduction.\n"
        "4. **Evaluation** - accuracy, precision, recall, F1 and confusion matrices on the test set.\n"
        "5. **Explanation** - Grad-CAM heatmaps for individual predictions."
    )


# ---------------------------------------------------------------------------
# Page 2: Image Classification
# ---------------------------------------------------------------------------
def choose_input_image():
    """Return (filename, bytes, true_label or None) from an upload or the test set."""
    source = st.radio("Image source", ["Upload an image", "Use a test-set image"], horizontal=True)

    if source == "Upload an image":
        uploaded = st.file_uploader("Upload a lung CT slice (PNG or JPG, max 10 MB)",
                                    type=["png", "jpg", "jpeg"])
        if uploaded is None:
            return None, None, None
        return uploaded.name, uploaded.getvalue(), None

    if not cfg.SPLITS_CSV.exists():
        st.warning("Test split not found. Run `python -m src.data_loader`.")
        return None, None, None
    test_table = pd.read_csv(cfg.SPLITS_CSV).query("split == 'test'").reset_index(drop=True)
    options = list(range(len(test_table)))
    choice = st.selectbox("Held-out test image (never used for training)", options,
                          format_func=lambda i: f"{test_table.loc[i, 'filename']} - true class: "
                                                f"{test_table.loc[i, 'label']}")
    row = test_table.loc[choice]
    return row["filename"], (cfg.PROJECT_ROOT / row["path"]).read_bytes(), row["label"]


def page_classification() -> None:
    st.title("Image Classification")
    show_disclaimer()

    available = trained_model_keys()
    if not available:
        st.error("No trained models found in models/. Run `python -m src.train` first.")
        return

    model_key = st.radio("Model", available, format_func=lambda k: cfg.MODELS[k]["display_name"],
                         horizontal=True)
    filename, data, true_label = choose_input_image()
    if data is None:
        st.info("Choose an image to continue.")
        return

    if not st.button("Run prediction", type="primary"):
        st.image(data, caption=filename, width=320)
        return

    model, gradcam_model = get_model(model_key)
    try:
        with st.spinner("Classifying and computing Grad-CAM..."):
            result = predict_with_explanation(model, gradcam_model, filename, data)
    except InvalidImageError as error:
        st.error(f"This file cannot be used: {error}")
        return

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.markdown(
            f'<div class="result"><div class="label">Predicted dataset category</div>'
            f'<div class="value">{result["class_name"]}</div>'
            f'<div class="label" style="margin-top:0.6rem">Model confidence</div>'
            f'<div class="value">{result["confidence"]:.1%}</div></div>',
            unsafe_allow_html=True,
        )
        if true_label is not None:
            verdict = "correct" if true_label == result["class_name"] else "incorrect"
            st.write(f"Dataset label of this test image: **{true_label}** (prediction {verdict}).")
    with right:
        st.write("**Probability for each category**")
        for name, probability in result["probabilities"].items():
            st.progress(probability, text=f"{name}: {probability:.1%}")
        st.caption("Confidence is the model's softmax probability. A high value means the model is "
                   "sure, not that it is right; it can be confidently wrong, especially on images "
                   "unlike the training data.")

    st.subheader("Grad-CAM explanation")
    c1, c2, c3 = st.columns(3)
    c1.image(result["original"], caption="Original image", width="stretch")
    c2.image(colorize_heatmap(result["heatmap"]), caption="Grad-CAM heatmap (red = high influence)",
             width="stretch")
    c3.image(result["overlay"], caption=f"Overlay for class '{result['class_name']}'", width="stretch")
    st.caption(
        "Grad-CAM shows the regions that increased this model's score for the predicted class. "
        "It is an interpretation aid, not evidence that the model found a tumour, and highlighted "
        "areas are not clinically meaningful by themselves."
    )
    st.warning("The model always picks one of its three categories, even for images that are not "
               "lung CT slices. Out-of-distribution images give meaningless results.")


# ---------------------------------------------------------------------------
# Page 3: Model Performance
# ---------------------------------------------------------------------------
def show_image_if_exists(path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{path.name} not found yet.")


def page_performance() -> None:
    st.title("Model Performance")
    st.write("All numbers below were produced by `python -m src.evaluate` on the held-out test set "
             "(images never used for training or model selection).")

    comparison_path = cfg.EVALUATION_DIR / "model_comparison.csv"
    if not comparison_path.exists():
        st.warning("No evaluation results yet. Run `python -m src.train` and then `python -m src.evaluate`.")
        return

    st.subheader("Model comparison (test set)")
    comparison = pd.read_csv(comparison_path, index_col=0)
    st.dataframe(comparison, width="stretch")
    st.caption("Macro averages treat the three classes equally, so the small Benign class matters as "
               "much as the large Malignant class. 'Malignant false negatives' are malignant test "
               "images that the model labelled Benign or Normal.")

    tabs = st.tabs([cfg.MODELS[key]["display_name"] for key in cfg.MODELS])
    for tab, key in zip(tabs, cfg.MODELS):
        with tab:
            metrics = read_json(cfg.EVALUATION_DIR / f"{key}_metrics.json")
            info = read_json(cfg.EVALUATION_DIR / f"{key}_training_info.json")
            if metrics is None:
                st.info("This model has not been evaluated yet.")
                continue

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test accuracy", f"{metrics['accuracy']:.1%}", border=True)
            c2.metric("Macro F1-score", f"{metrics['macro_f1']:.3f}", border=True)
            c3.metric("Malignant recall", f"{metrics['per_class']['Malignant']['recall']:.1%}", border=True)
            c4.metric("Malignant missed", f"{metrics['malignant_false_negatives']} of "
                      f"{metrics['malignant_test_images']}", border=True)

            report = pd.read_csv(cfg.EVALUATION_DIR / f"{key}_classification_report.csv", index_col=0)
            st.write("**Classification report**")
            st.dataframe(report, width="stretch")

            left, right = st.columns(2)
            with left:
                show_image_if_exists(cfg.CONFUSION_DIR / f"{key}_confusion_matrix.png", "Confusion matrix")
            with right:
                show_image_if_exists(cfg.GRADCAM_DIR / f"{key}_gradcam_examples.png",
                                     "Grad-CAM examples on test images")
            show_image_if_exists(cfg.GRAPHS_DIR / f"{key}_training_curves.png",
                                 "Training and validation accuracy / loss per epoch")
            if info:
                st.caption(f"Trained for {info['epochs_run']} epochs in {info['training_seconds'] / 60:.1f} "
                           f"minutes on {info['hardware']}; best validation loss at epoch {info['best_epoch']}.")


# ---------------------------------------------------------------------------
# Page 4: About
# ---------------------------------------------------------------------------
def page_about() -> None:
    st.title("About this project")

    st.subheader("Methodology")
    st.markdown(
        "- **Data cleaning:** byte-identical duplicate files were removed, and images that were "
        "near-identical to an image with a different label were excluded because their label is uncertain.\n"
        "- **Leakage control:** the dataset has no patient IDs. Near-identical slices (32 x 32 thumbnails "
        f"differing by less than {cfg.SIMILARITY_THRESHOLD:.0%} on average) were grouped and each group was "
        "placed in only one split using StratifiedGroupKFold.\n"
        "- **Preprocessing:** grayscale, aspect-preserving resize with padding to 224 x 224, gray copied to "
        "3 channels; each model rescales pixels internally.\n"
        "- **Augmentation (training only):** small rotations, zoom, shifts and contrast changes. No flips.\n"
        "- **Models:** a 4-block custom CNN (about 0.42 M parameters) and MobileNetV2 pretrained on "
        "ImageNet (about 2.26 M parameters), trained with class weights, early stopping, checkpointing "
        "and learning-rate reduction.\n"
        "- **Evaluation:** one run on the untouched test set with accuracy, precision, recall, F1 and "
        "confusion matrices.\n"
        "- **Explainability:** Grad-CAM on the last convolutional feature maps of each model."
    )

    st.subheader("Dataset source")
    st.write(f"{cfg.DATASET_CITATION}")
    st.write(f"Licence: {cfg.DATASET_LICENSE}. Dataset page: {cfg.DATASET_URL}")

    summary = read_json(cfg.SPLIT_SUMMARY_JSON)
    if summary:
        test_counts = summary["counts"]["test"]
        test_total, test_benign = sum(test_counts.values()), test_counts["Benign"]
        test_size_note = (f"The test set is small ({test_total} images, only {test_benign} Benign), so each "
                          f"Benign error changes Benign recall by about {100 / test_benign:.0f} percentage points.")
    else:
        test_size_note = "The test set is small, so single errors change per-class scores noticeably."

    st.subheader("Limitations")
    st.markdown(
        "- Small dataset: about 1,000 slices from only 110 cases, all from two hospitals in one country "
        "and one scanner family. Results may not transfer to other hospitals or scanners.\n"
        "- No patient IDs: similarity grouping reduces leakage but cannot guarantee that slices of one "
        "patient never appear in two splits.\n"
        "- Labels belong to the whole case. A slice from a 'Malignant' case may not show the tumour.\n"
        f"- {test_size_note}\n"
        "- 2D slices are classified one at a time; radiologists read the full 3D scan with clinical history.\n"
        "- Grad-CAM shows model attention, not tumour location, and is coarse (7 x 7 cells for MobileNetV2).\n"
        "- The model has not been validated clinically and has no regulatory approval."
    )
    show_disclaimer()


PAGES = {
    "Dashboard": page_dashboard,
    "Image Classification": page_classification,
    "Model Performance": page_performance,
    "About": page_about,
}

with st.sidebar:
    st.markdown("### Lung CT Classification")
    st.caption("Custom CNN vs MobileNetV2, with Grad-CAM")
    selected_page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Academic experiment. Not for medical use.")

PAGES[selected_page]()
