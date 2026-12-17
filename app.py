
import hashlib
import json
import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
GALLERY_DIR = ASSETS_DIR / "gallery"
GALLERY_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = BASE_DIR / "brain_tumor_cnn.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
METRICS_PATH = BASE_DIR / "metrics.json"
REPORT_PATH = BASE_DIR / "classification_report.csv"
MATRIX_PATH = BASE_DIR / "confusion_matrix.csv"
CURVES_PATH = BASE_DIR / "training_curves.png"
DB_PATH = BASE_DIR / "predictions.db"

st.set_page_config(
    page_title="BrainScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. CUSTOM DESIGN
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #081321;
    --sidebar: #0c1a2a;
    --panel: #12263b;
    --border: #263f55;
    --teal: #35c9b8;
    --text: #edf5fc;
    --muted: #91a8ba;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 85% 0%, rgba(31,115,132,.13), transparent 28%),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(8,19,33,.88);
}

[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

.brand {
    padding: 10px 0 22px;
}

.brand-icon {
    font-size: 38px;
}

.brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
}

.brand-name span {
    color: var(--teal);
}

.brand-sub {
    color: var(--muted);
    font-size: 10px;
    letter-spacing: 2px;
}

.eyebrow {
    color: var(--teal);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.hero {
    background:
        radial-gradient(circle at 85% 40%, rgba(53,201,184,.2), transparent 30%),
        linear-gradient(120deg,#142c43,#102b3c 68%,#123d47);
    border: 1px solid #2b5868;
    border-radius: 22px;
    padding: 34px;
    margin: 5px 0 24px;
}

.hero h1 {
    font-size: clamp(32px,4vw,48px);
    line-height: 1.1;
    margin: 5px 0 12px;
}

.hero p {
    color: #bdd0dd;
    line-height: 1.7;
    max-width: 680px;
}

.hero-tag {
    display: inline-block;
    border: 1px solid rgba(128,217,229,.35);
    color: #a7eee5;
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 11px;
}

.panel, .metric-card {
    background: linear-gradient(145deg,#162d43,#102238);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 14px;
}

.metric-card {
    min-height: 112px;
}

.metric-label {
    color: var(--muted);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: var(--teal);
    font-family: 'Space Grotesk',sans-serif;
    font-size: 27px;
    font-weight: 700;
    margin-top: 9px;
    overflow-wrap: anywhere;
}

.section-title {
    font-family: 'Space Grotesk',sans-serif;
    font-size: 21px;
    font-weight: 600;
    margin: 26px 0 14px;
}

.muted {
    color: var(--muted);
}

.scan-frame {
    background: #050b13;
    border: 1px solid #2b465d;
    border-radius: 16px;
    padding: 10px;
}

div.stButton > button {
    background: linear-gradient(100deg,#1ca99f,#42d1c0);
    color: #071923;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
    transition: .18s ease;
}

div.stButton > button:hover {
    background: #79e7da;
    color: #071923;
    transform: translateY(-1px);
    border: 0;
}

[data-testid="stFileUploader"] {
    background: #12263b;
    border: 1px dashed #3d7181;
    border-radius: 14px;
    padding: 13px;
}

[data-testid="stMetric"] {
    background: #12263b;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 14px;
}

[data-testid="stMetricValue"] {
    color: var(--teal);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

hr {
    border-color: var(--border);
}

footer, #MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. MODEL AND CLASS LOADING
# ==========================================================

@st.cache_resource(show_spinner="Loading trained CNN...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("brain_tumor_cnn.keras is missing.")

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


@st.cache_data
def load_classes():
    if not CLASSES_PATH.exists():
        raise FileNotFoundError("class_names.json is missing.")

    with open(CLASSES_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return [str(x) for x in data]

    if isinstance(data, dict):
        try:
            return [
                str(data[key])
                for key in sorted(data, key=lambda x: int(x))
            ]
        except (ValueError, TypeError):
            return [str(x) for x in data.values()]

    raise ValueError("Invalid class_names.json format.")


def has_rescaling(layer):
    if isinstance(layer, tf.keras.layers.Rescaling):
        return True

    children = getattr(layer, "layers", None)

    if children:
        return any(has_rescaling(child) for child in children)

    return False


def preprocess_image(image, model):
    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    height = int(input_shape[1] or 224)
    width = int(input_shape[2] or 224)

    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(image, dtype=np.float32)

    # Assumes the training pipeline used 0-1 scaling
    # when the model has no embedded Rescaling layer.
    embedded_rescaling = any(
        has_rescaling(layer) for layer in model.layers
    )

    if not embedded_rescaling:
        array = array / 255.0

    return np.expand_dims(array, axis=0)


# ==========================================================
# 4. DATABASE AND AUTOMATIC MIGRATION
# ==========================================================

def initialize_database():
    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                image_hash TEXT,
                predicted_class TEXT,
                confidence REAL,
                timestamp TEXT
            )
        """)

        existing_columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(predictions)"
            ).fetchall()
        }

        required_columns = {
            "filename": "TEXT",
            "image_hash": "TEXT",
            "predicted_class": "TEXT",
            "confidence": "REAL",
            "timestamp": "TEXT"
        }

        for column, data_type in required_columns.items():
            if column not in existing_columns:
                conn.execute(
                    f"ALTER TABLE predictions ADD COLUMN {column} {data_type}"
                )

        conn.commit()


def save_prediction(filename, image_hash, predicted_class, confidence):
    with sqlite3.connect(DB_PATH) as conn:

        existing = conn.execute(
            "SELECT id FROM predictions WHERE image_hash = ? LIMIT 1",
            (image_hash,)
        ).fetchone()

        if existing:
            return False

        conn.execute("""
            INSERT INTO predictions
            (filename, image_hash, predicted_class, confidence, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (
            filename,
            image_hash,
            predicted_class,
            float(confidence),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        conn.commit()

    return True


def get_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("""
            SELECT id, filename, predicted_class, confidence, timestamp
            FROM predictions
            ORDER BY id DESC
        """, conn)


initialize_database()


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def metric_card(label, value):
    st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{escape(str(label))}</div>
            <div class="metric-value">{escape(str(value))}</div>
        </div>
    """, unsafe_allow_html=True)


def format_class(name):
    return str(name).replace("_", " ").replace("-", " ").title()


def style_chart(fig, height=350):
    fig.update_layout(
        paper_bgcolor="#102238",
        plot_bgcolor="#102238",
        font={"color": "#edf5fc"},
        height=height,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    fig.update_xaxes(gridcolor="#263f55")
    fig.update_yaxes(gridcolor="#263f55")

    return fig


def display_gallery():
    st.markdown(
        '<div class="section-title">MRI Scan Library</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Add real example MRI scans to assets/gallery. "
        "These are illustrative dataset examples, not diagnoses."
    )

    categories = [
        ("glioma", "Glioma"),
        ("meningioma", "Meningioma"),
        ("notumor", "No Tumor"),
        ("pituitary", "Pituitary")
    ]

    files = list(GALLERY_DIR.glob("*"))

    columns = st.columns(4, gap="medium")

    for column, (key, label) in zip(columns, categories):

        with column:
            st.markdown(f"**{label}**")

            matches = [
                file for file in files
                if file.suffix.lower() in {
                    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
                }
                and key in file.stem.lower()
            ]

            if key == "notumor":
                matches += [
                    file for file in files
                    if "normal" in file.stem.lower()
                    or "no_tumor" in file.stem.lower()
                ]

            if matches:
                try:
                    with Image.open(matches[0]) as image:
                        st.image(
                            image.convert("RGB"),
                            use_container_width=True
                        )
                    st.caption("Example MRI scan")
                except Exception:
                    st.info("Could not open image.")
            else:
                st.markdown("""
                    <div class="panel" style="text-align:center; min-height:120px;">
                        <div style="font-size:30px;">＋</div>
                        <div class="muted">Add example scan</div>
                    </div>
                """, unsafe_allow_html=True)


# ==========================================================
# 6. SIDEBAR NAVIGATION
# ==========================================================

PAGES = [
    "Overview",
    "MRI Studio",
    "Prediction History",
    "Model Performance",
    "About Project"
]

if "page" not in st.session_state:
    st.session_state.page = "Overview"

with st.sidebar:

    st.markdown("""
        <div class="brand">
            <div class="brand-icon">🧠</div>
            <div class="brand-name">BrainScan <span>AI</span></div>
            <div class="brand-sub">MRI INTELLIGENCE PLATFORM</div>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    selected_page = st.radio(
        "WORKSPACE",
        PAGES,
        key="page"
    )

    st.divider()
    st.markdown("**SYSTEM STATUS**")

    if MODEL_PATH.exists() and CLASSES_PATH.exists():
        st.success("Model files detected")
    else:
        st.error("Model files missing")

    st.caption("TensorFlow / Keras")
    st.caption("SQLite prediction history")
    st.caption("Educational research prototype")


# ==========================================================
# 7. OVERVIEW
# ==========================================================

if selected_page == "Overview":

    st.markdown("""
        <div class="hero">
            <div class="eyebrow">
                DEEP LEARNING · MEDICAL IMAGE CLASSIFICATION
            </div>
            <h1>See beyond the scan.</h1>
            <p>
                Explore a four-class brain MRI image-classification model.
                Upload a scan, review the CNN output and explore model
                evaluation results in one workspace.
            </p>
            <span class="hero-tag">
                CNN · 224 × 224 INPUT · FOUR CLASS OUTPUT
            </span>
        </div>
    """, unsafe_allow_html=True)

    history = get_history()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Model Architecture", "CNN")

    with c2:
        metric_card("Held-out Test Accuracy", "86.62%")

    with c3:
        metric_card("Dataset Classes", "04")

    with c4:
        metric_card("Saved Predictions", len(history))

    st.markdown(
        '<div class="section-title">Your Workspace</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("""
            <div class="panel">
                <div style="font-size:30px;">🔬</div>
                <h3>MRI Studio</h3>
                <p class="muted">
                    Upload and preview MRI images, run CNN inference
                    and inspect the class score distribution.
                </p>
            </div>
        """, unsafe_allow_html=True)

        if st.button("Open MRI Studio →", use_container_width=True):
            st.session_state.page = "MRI Studio"
            st.rerun()

    with right:
        st.markdown("""
            <div class="panel">
                <div style="font-size:30px;">📊</div>
                <h3>Model Performance</h3>
                <p class="muted">
                    Review training curves, confusion matrix,
                    classification report and evaluation metrics.
                </p>
            </div>
        """, unsafe_allow_html=True)

        if st.button("Explore Model Results →", use_container_width=True):
            st.session_state.page = "Model Performance"
            st.rerun()

    display_gallery()

    st.markdown(
        '<div class="section-title">Recent Activity</div>',
        unsafe_allow_html=True
    )

    if history.empty:
        st.info("No predictions saved yet.")
    else:
        recent = history.head(5).copy()
        recent["predicted_class"] = recent["predicted_class"].map(format_class)
        recent["confidence"] = recent["confidence"].map(
            lambda x: f"{x:.2f}%"
        )
        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "86.62% is the previously measured test accuracy. "
        "It is not a guarantee for newly uploaded scans."
    )


# ==========================================================
# 8. MRI STUDIO
# ==========================================================

elif selected_page == "MRI Studio":

    st.markdown(
        '<div class="eyebrow">ANALYSIS WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.title("MRI Analysis Studio")
    st.caption("Upload a brain MRI image for CNN classification.")

    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"],
        help="Upload one image at a time."
    )

    if uploaded_file is None:

        st.markdown("""
            <div class="panel" style="text-align:center;padding:40px 20px;">
                <div style="font-size:48px;">🧠</div>
                <h3>Ready for scan review</h3>
                <p class="muted">
                    Your uploaded scan will appear here with image details
                    before analysis.
                </p>
            </div>
        """, unsafe_allow_html=True)

        display_gallery()

    else:

        try:
            raw_bytes = uploaded_file.getvalue()
            image_hash = hashlib.sha256(raw_bytes).hexdigest()

            with Image.open(uploaded_file) as opened:
                scan_image = ImageOps.exif_transpose(opened).convert("RGB")

            width, height = scan_image.size

            left, right = st.columns([1.15, 0.85], gap="large")

            with left:
                st.markdown("### Scan Preview")

                st.markdown(
                    '<div class="scan-frame">',
                    unsafe_allow_html=True
                )

                st.image(
                    scan_image,
                    caption="Uploaded Brain MRI Scan",
                    use_container_width=True
                )

                st.markdown("</div>", unsafe_allow_html=True)

            with right:
                st.markdown("### Scan Details")

                st.markdown(f"""
                    <div class="panel">
                        <div class="metric-label">FILE NAME</div>
                        <div style="font-weight:600;margin:8px 0 18px;overflow-wrap:anywhere;">
                            {escape(uploaded_file.name)}
                        </div>

                        <div class="metric-label">IMAGE DIMENSIONS</div>
                        <div style="font-weight:600;margin:8px 0 18px;">
                            {width} × {height} pixels
                        </div>

                        <div class="metric-label">COLOR MODE</div>
                        <div style="font-weight:600;margin-top:8px;">RGB</div>
                    </div>
                """, unsafe_allow_html=True)

                analyze = st.button(
                    "✦ Analyse MRI Scan",
                    use_container_width=True
                )

            # Remove previous result when a different image is uploaded.
            previous = st.session_state.get("prediction_result")

            if previous and previous["image_hash"] != image_hash:
                st.session_state.pop("prediction_result", None)
                previous = None

            if analyze:

                try:
                    with st.spinner("Running CNN analysis..."):

                        model = load_model()
                        class_names = load_classes()

                        model_input = preprocess_image(
                            scan_image,
                            model
                        )

                        scores = np.asarray(
                            model.predict(model_input, verbose=0)[0],
                            dtype=np.float64
                        )

                        if len(scores) != len(class_names):
                            raise ValueError(
                                "Model outputs do not match class_names.json."
                            )

                        if not np.all(np.isfinite(scores)):
                            raise ValueError("Invalid model output.")

                        index = int(np.argmax(scores))
                        predicted_class = class_names[index]
                        confidence = float(scores[index] * 100)

                        saved = save_prediction(
                            uploaded_file.name,
                            image_hash,
                            predicted_class,
                            confidence
                        )

                        st.session_state.prediction_result = {
                            "image_hash": image_hash,
                            "filename": uploaded_file.name,
                            "predicted_class": predicted_class,
                            "confidence": confidence,
                            "scores": scores.tolist(),
                            "classes": class_names,
                            "saved": saved
                        }

                    previous = st.session_state.prediction_result

                except Exception as error:
                    st.error(f"Analysis failed: {error}")
                    previous = None

            if previous and previous["image_hash"] == image_hash:

                result = previous

                st.divider()

                st.markdown(
                    '<div class="eyebrow">MODEL OUTPUT</div>',
                    unsafe_allow_html=True
                )

                st.markdown("## Prediction Report")

                result_left, result_right = st.columns(2)

                with result_left:
                    metric_card(
                        "Predicted Dataset Class",
                        format_class(result["predicted_class"])
                    )

                with result_right:
                    metric_card(
                        "Model Output Score",
                        f'{result["confidence"]:.2f}%'
                    )

                if result["saved"]:
                    st.success("Prediction saved to history.")
                else:
                    st.info("This image already exists in your history.")

                probability_df = pd.DataFrame({
                    "Class": [
                        format_class(x) for x in result["classes"]
                    ],
                    "Score": [
                        x * 100 for x in result["scores"]
                    ]
                }).sort_values("Score", ascending=True)

                st.markdown("### Class Score Distribution")

                fig = px.bar(
                    probability_df,
                    x="Score",
                    y="Class",
                    orientation="h",
                    text="Score",
                    color="Score",
                    color_continuous_scale=["#24536b", "#35c9b8"]
                )

                fig.update_traces(
                    texttemplate="%{text:.2f}%",
                    textposition="outside"
                )

                fig.update_layout(
                    xaxis_title="Model output score (%)",
                    yaxis_title="",
                    xaxis_range=[
                        0,
                        max(110, probability_df["Score"].max() + 10)
                    ],
                    coloraxis_showscale=False
                )

                st.plotly_chart(
                    style_chart(fig, 330),
                    use_container_width=True
                )

                st.warning(
                    "Educational demonstration only. The model output "
                    "is not a clinical probability or confirmed diagnosis. "
                    "Do not use it to make medical decisions. A qualified "
                    "radiologist must interpret MRI scans."
                )

        except Exception as error:
            st.error(f"Could not open this image: {error}")


# ==========================================================
# 9. PREDICTION HISTORY
# ==========================================================

elif selected_page == "Prediction History":

    st.markdown(
        '<div class="eyebrow">LOCAL ACTIVITY RECORDS</div>',
        unsafe_allow_html=True
    )

    st.title("Prediction History")
    st.caption("Your records are stored locally in predictions.db.")

    history = get_history()

    if history.empty:

        st.info(
            "No prediction records yet. Analyse an MRI scan to create one."
        )

    else:

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("Total Saved Scans", len(history))

        with c2:
            metric_card(
                "Average Output Score",
                f'{history["confidence"].mean():.2f}%'
            )

        with c3:
            metric_card(
                "Classes Predicted",
                history["predicted_class"].nunique()
            )

        st.markdown(
            '<div class="section-title">Saved Records</div>',
            unsafe_allow_html=True
        )

        display_data = history.copy()

        display_data["predicted_class"] = (
            display_data["predicted_class"].map(format_class)
        )

        display_data["confidence"] = display_data["confidence"].map(
            lambda x: f"{x:.2f}%"
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        counts = (
            history["predicted_class"]
            .value_counts()
            .rename_axis("Class")
            .reset_index(name="Scans")
        )

        counts["Class"] = counts["Class"].map(format_class)

        st.markdown("### Prediction Distribution")

        fig = px.pie(
            counts,
            names="Class",
            values="Scans",
            hole=0.6,
            color_discrete_sequence=[
                "#35c9b8",
                "#80d9e5",
                "#5186b3",
                "#a18be2"
            ]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.download_button(
            "Download History as CSV",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="brainscan_prediction_history.csv",
            mime="text/csv"
        )


# ==========================================================
# 10. MODEL PERFORMANCE
# ==========================================================

elif selected_page == "Model Performance":

    st.markdown(
        '<div class="eyebrow">EVALUATION & MODEL INSIGHTS</div>',
        unsafe_allow_html=True
    )

    st.title("Model Performance")
    st.caption("Evaluation artifacts exported from your trained CNN.")

    if METRICS_PATH.exists():

        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as file:
                metrics = json.load(file)

            st.markdown("### Evaluation Metrics")

            if isinstance(metrics, dict):

                numeric = [
                    (key, value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                ]

                other = [
                    (key, value)
                    for key, value in metrics.items()
                    if not isinstance(value, (int, float))
                ]

                if numeric:
                    columns = st.columns(min(4, len(numeric)))

                    for i, (key, value) in enumerate(numeric):
                        with columns[i % len(columns)]:
                            metric_card(
                                key.replace("_", " ").title(),
                                f"{value:.4f}"
                            )

                for key, value in other:
                    st.write(f"**{key.replace('_', ' ').title()}:** {value}")

            else:
                st.json(metrics)

        except Exception as error:
            st.error(f"Could not read metrics.json: {error}")

    else:
        st.info("metrics.json was not found.")

    if CURVES_PATH.exists():

        st.markdown(
            '<div class="section-title">Training and Validation Curves</div>',
            unsafe_allow_html=True
        )

        st.image(
            str(CURVES_PATH),
            use_container_width=True
        )

    else:
        st.info("training_curves.png was not found.")

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown("### Confusion Matrix")

        if MATRIX_PATH.exists():

            try:
                matrix = pd.read_csv(
                    MATRIX_PATH,
                    index_col=0
                )

                st.dataframe(
                    matrix,
                    use_container_width=True
                )

                numeric_matrix = matrix.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if numeric_matrix.notna().all().all():

                    fig = px.imshow(
                        numeric_matrix,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Teal",
                        labels={
                            "x": "Predicted Class",
                            "y": "Actual Class",
                            "color": "Count"
                        }
                    )

                    st.plotly_chart(
                        style_chart(fig, 370),
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Could not read confusion matrix: {error}")

        else:
            st.info("confusion_matrix.csv was not found.")

    with right:

        st.markdown("### Classification Report")

        if REPORT_PATH.exists():

            try:
                report = pd.read_csv(
                    REPORT_PATH,
                    index_col=0
                )

                st.dataframe(
                    report,
                    use_container_width=True
                )

            except Exception as error:
                st.error(f"Could not read report: {error}")

        else:
            st.info("classification_report.csv was not found.")


# ==========================================================
# 11. ABOUT PROJECT
# ==========================================================

elif selected_page == "About Project":

    st.markdown(
        '<div class="eyebrow">PROJECT INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.title("About BrainScan AI")

    st.markdown("""
        <div class="hero">
            <div class="eyebrow">COMPUTER VISION · DEEP LEARNING</div>
            <h1>Brain MRI Classification with CNNs.</h1>
            <p>
                BrainScan AI is an academic image-classification prototype
                built using a Convolutional Neural Network. It classifies
                uploaded images into four categories from the training dataset.
            </p>
            <span class="hero-tag">RESEARCH & LEARNING PROTOTYPE</span>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### Dataset Classes")

    categories = [
        ("Glioma", "Tumour category in the dataset."),
        ("Meningioma", "Tumour category in the dataset."),
        ("No Tumor", "No-tumour image category."),
        ("Pituitary", "Pituitary tumour category.")
    ]

    columns = st.columns(4)

    for column, (name, description) in zip(columns, categories):

        with column:
            st.markdown(f"""
                <div class="panel">
                    <h4 style="color:#35c9b8;">{name}</h4>
                    <p class="muted">{description}</p>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("### Technology Stack")

    st.markdown("""
    - **Python:** Application logic
    - **TensorFlow / Keras:** Deep learning framework
    - **CNN:** Image classification architecture
    - **Streamlit:** Interactive web application
    - **Pillow and NumPy:** Image processing
    - **Pandas and Plotly:** Data analysis and charts
    - **SQLite:** Local prediction history
    """)

    st.markdown("### Project Limitations")

    st.warning(
        "This application performs image classification only. "
        "It does not segment tumours, measure tumour size, determine "
        "tumour stage or recommend treatment. It is not a validated "
        "medical device and cannot replace a radiologist."
    )


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()

st.markdown("""
    <div style="text-align:center;color:#7891a5;font-size:11px;padding:10px;">
        BRAINSCAN AI · DEEP LEARNING PROJECT · EDUCATIONAL PROTOTYPE
    </div>
""", unsafe_allow_html=True)
