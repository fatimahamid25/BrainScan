
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="BrainScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "brain_tumor_cnn.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
METRICS_PATH = BASE_DIR / "metrics.json"

IMAGE_SIZE = (224, 224)

# Keep this consistent with your original Colab preprocessing.
NORMALIZE_INPUT = False

DEFAULT_CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 85% 0%, rgba(39,211,194,.10), transparent 28%),
        linear-gradient(145deg, #08111f, #0b1727 55%, #0a1928);
    color: #edf5fb;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: #0b1727;
    border-right: 1px solid rgba(145,164,186,.13);
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif;
    color: #f1f7fc;
}

.brand {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    color: #f3f8fc;
}

.brand span {
    color: #27d3c2;
}

.eyebrow {
    color: #27d3c2;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: clamp(30px, 4vw, 43px);
    font-weight: 800;
    color: #f1f7fc;
    margin-bottom: 10px;
}

.hero-subtitle {
    color: #9eb0c4;
    font-size: 15px;
    line-height: 1.7;
}

.panel {
    background: linear-gradient(145deg, #13243a, #0e1d2f);
    border: 1px solid rgba(145,164,186,.14);
    border-radius: 18px;
    padding: 22px;
    height: 100%;
}

.metric-label {
    color: #91a4ba;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 700;
}

.metric-value {
    color: #f1f7fc;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.metric-note {
    color: #91a4ba;
    font-size: 12px;
}

.result-name {
    color: #f2f8fc;
    font-family: 'Manrope', sans-serif;
    font-size: 28px;
    font-weight: 800;
}

.confidence {
    color: #27d3c2;
    font-family: 'Manrope', sans-serif;
    font-size: 36px;
    font-weight: 800;
}

.small-muted {
    color: #91a4ba;
    font-size: 13px;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid rgba(39,211,194,.45);
    background: rgba(39,211,194,.12);
    color: #dffefa;
    font-weight: 700;
    min-height: 42px;
    transition: all .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #27d3c2;
    background: rgba(39,211,194,.2);
    color: white;
}

[data-testid="stFileUploader"] {
    background: rgba(19,36,58,.6);
    border: 1px dashed rgba(39,211,194,.4);
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stMetric"] {
    background: rgba(19,36,58,.8);
    border: 1px solid rgba(145,164,186,.13);
    border-radius: 14px;
    padding: 14px;
}

.disclaimer {
    background: rgba(255,184,77,.08);
    border: 1px solid rgba(255,184,77,.25);
    border-radius: 12px;
    padding: 13px 16px;
    color: #e9c995;
    font-size: 12px;
    line-height: 1.6;
}

hr {
    border-color: rgba(145,164,186,.15);
}

footer, #MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD MODEL AND PROJECT FILES
# =========================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def load_classes():
    try:
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            if "class_names" in data:
                return data["class_names"]

            return [
                data[key]
                for key in sorted(data, key=lambda x: int(x))
            ]

    except (FileNotFoundError, json.JSONDecodeError, ValueError):
        pass

    return DEFAULT_CLASSES


def load_metrics():
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class_names = load_classes()
metrics = load_metrics()

try:
    model = load_model()
    model_ready = True

except Exception as error:
    model = None
    model_ready = False

    st.error("Unable to load the CNN model.")

    with st.expander("Technical details"):
        st.code(str(error))


# =========================================================
# 4. IMAGE PREPROCESSING
# =========================================================

def prepare_image(image):
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    if NORMALIZE_INPUT:
        image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array, image


# =========================================================
# 5. PREDICTION FUNCTION
# =========================================================

def predict_image(image):
    processed_image, preview = prepare_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]

    predictions = np.asarray(
        predictions,
        dtype=np.float64
    )

    # Handle logits or probability outputs.
    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(np.sum(predictions), 1.0, atol=1e-3)
    ):
        exp_values = np.exp(
            predictions - np.max(predictions)
        )
        probabilities = exp_values / np.sum(exp_values)

    else:
        total = np.sum(predictions)

        if total <= 0:
            raise ValueError("The model returned invalid scores.")

        probabilities = predictions / total

    if len(probabilities) != len(class_names):
        raise ValueError(
            "Model output classes do not match class_names.json."
        )

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    return predicted_class, confidence, probabilities, preview


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def pretty_class(name):
    if name.lower() == "notumor":
        return "No Tumor"

    return name.replace("_", " ").title()


def metric_card(label, value, note):
    st.html(f"""
    <div class="panel">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """)


def page_header(label, title, subtitle):
    st.html(f"""
    <div>
        <div class="eyebrow">{label}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
    </div>
    """)

    st.write("")


def disclaimer():
    st.html("""
    <div class="disclaimer">
        <strong>Educational use only.</strong>
        This application demonstrates AI-based MRI image classification.
        It is not a medical device and cannot provide a clinical diagnosis
        or treatment recommendation. Always consult a qualified medical
        professional for medical interpretation.
    </div>
    """)


# =========================================================
# 7. SESSION STATE
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_upload_id" not in st.session_state:
    st.session_state.last_upload_id = None


# =========================================================
# 8. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.html("""
    <div class="brand">BrainScan<span> AI</span></div>
    """)

    st.caption("MRI CLASSIFICATION SYSTEM")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "MRI Analyzer",
            "Model Insights",
            "About"
        ],
        key="navigation_page"
    )

    st.markdown("---")
    st.markdown("**PROJECT STATUS**")

    if model_ready:
        st.html("""
        <span style="color:#27d3c2;font-weight:700;">
            ● CNN Model Ready
        </span>
        """)
    else:
        st.error("CNN Model Unavailable")

    st.caption("Local inference · Four MRI classes")


# =========================================================
# 9. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    page_header(
        "DEEP LEARNING · MEDICAL IMAGE CLASSIFICATION",
        "Brain MRI Intelligence",
        "An intelligent MRI classification interface powered by "
        "a trained Convolutional Neural Network."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Model Status",
            "Ready" if model_ready else "Unavailable",
            "Trained CNN model"
        )

    with col2:
        metric_card(
            "Image Input",
            "224 × 224",
            "RGB image format"
        )

    with col3:
        metric_card(
            "Session Analyses",
            str(len(st.session_state.prediction_history)),
            "Current session"
        )

    st.write("")

    left, right = st.columns(
        [1.35, 1],
        gap="large"
    )

    with left:

        st.markdown("### What BrainScan AI does")

        st.html("""
        <div class="panel">
            <h3 style="color:#edf5fb;">MRI Image Classification</h3>

            <p style="color:#a9bbce;line-height:1.8;">
                Upload a brain MRI image and let the trained CNN model
                classify it into one of four dataset categories.
                View the predicted class, confidence score, and
                class-wise probability distribution.
            </p>

            <div style="display:flex;flex-wrap:wrap;gap:8px;">
                <span style="background:#173b48;color:#8df4e8;padding:7px 11px;border-radius:20px;">Glioma</span>
                <span style="background:#173b48;color:#8df4e8;padding:7px 11px;border-radius:20px;">Meningioma</span>
                <span style="background:#173b48;color:#8df4e8;padding:7px 11px;border-radius:20px;">No Tumor</span>
                <span style="background:#173b48;color:#8df4e8;padding:7px 11px;border-radius:20px;">Pituitary</span>
            </div>
        </div>
        """)

    with right:

        st.markdown("### Analysis workflow")

        st.html("""
        <div class="panel">
            <p style="color:#27d3c2;font-weight:700;">01 · Upload</p>
            <p class="small-muted">Select a brain MRI image.</p>

            <hr>

            <p style="color:#27d3c2;font-weight:700;">02 · Preprocess</p>
            <p class="small-muted">Resize and convert the image to RGB.</p>

            <hr>

            <p style="color:#27d3c2;font-weight:700;">03 · Predict</p>
            <p class="small-muted">Run inference through the CNN.</p>

            <hr>

            <p style="color:#27d3c2;font-weight:700;">04 · Review</p>
            <p class="small-muted">View prediction and class scores.</p>
        </div>
        """)

    st.write("")

    st.info(
        "Select **MRI Analyzer** from the sidebar to start an analysis."
    )

    disclaimer()


# =========================================================
# 10. MRI ANALYZER PAGE
# =========================================================

elif page == "MRI Analyzer":

    page_header(
        "IMAGE ANALYSIS",
        "MRI Scan Analyzer",
        "Upload a brain MRI image to generate a CNN classification result."
    )

    if not model_ready:

        st.warning(
            "The CNN model is unavailable. "
            "Check that the model file is in your project folder."
        )

    else:

        upload_col, result_col = st.columns(
            [1, 1.15],
            gap="large"
        )

        with upload_col:

            st.markdown("### Upload MRI Image")

            uploaded_file = st.file_uploader(
                "Choose a JPG, JPEG or PNG image",
                type=["jpg", "jpeg", "png"],
                key="mri_uploader"
            )

            uploaded_image = None

            if uploaded_file is not None:

                try:
                    uploaded_image = Image.open(
                        uploaded_file
                    ).copy()

                    st.image(
                        uploaded_image,
                        caption="Uploaded MRI Image",
                        use_container_width=True
                    )

                    st.caption(
                        f"Image dimensions: "
                        f"{uploaded_image.size[0]} × "
                        f"{uploaded_image.size[1]}"
                    )

                except Exception:
                    st.error("Unable to open this image.")

            else:

                st.html("""
                <div class="panel" style="text-align:center;padding:40px;">
                    <div style="font-size:42px;">🧠</div>
                    <h3>MRI Preview</h3>
                    <p class="small-muted">
                        Your uploaded scan will appear here.
                    </p>
                </div>
                """)

            analyze = st.button(
                "Analyze MRI Image",
                type="primary",
                use_container_width=True,
                disabled=uploaded_image is None
            )

            if uploaded_file is not None:
                current_upload_id = (
                    uploaded_file.name,
                    len(uploaded_file.getvalue())
                )

                if current_upload_id != st.session_state.last_upload_id:
                    st.session_state.last_upload_id = current_upload_id
                    st.session_state.last_result = None

        with result_col:

            st.markdown("### Classification Result")

            if analyze and uploaded_image is not None:

                try:

                    with st.spinner("Analyzing MRI image..."):

                        (
                            predicted_class,
                            confidence,
                            probabilities,
                            preview
                        ) = predict_image(uploaded_image)

                    confidence_percent = confidence * 100

                    result = {
                        "prediction": predicted_class,
                        "confidence": confidence,
                        "probabilities": probabilities.tolist(),
                        "image_name": uploaded_file.name,
                        "preview": preview
                    }

                    st.session_state.last_result = result

                    st.session_state.prediction_history.insert(
                        0,
                        {
                            "Time": datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "Image": uploaded_file.name,
                            "Prediction": pretty_class(predicted_class),
                            "Confidence": f"{confidence_percent:.2f}%"
                        }
                    )

                    st.session_state.prediction_history = (
                        st.session_state.prediction_history[:10]
                    )

                except Exception as error:

                    st.error("Prediction failed.")

                    with st.expander("Technical details"):
                        st.code(str(error))

            result = st.session_state.last_result

            if result is not None:

                confidence_percent = result["confidence"] * 100

                st.html(f"""
                <div class="panel">
                    <div class="metric-label">
                        PREDICTED DATASET CLASS
                    </div>

                    <div class="result-name">
                        {pretty_class(result["prediction"])}
                    </div>

                    <br>

                    <div class="metric-label">
                        MODEL CONFIDENCE
                    </div>

                    <div class="confidence">
                        {confidence_percent:.2f}%
                    </div>

                    <div class="small-muted">
                        Highest model output for this image
                    </div>
                </div>
                """)

                st.write("")

                probability_df = pd.DataFrame({
                    "Class": [
                        pretty_class(name)
                        for name in class_names
                    ],
                    "Probability": result["probabilities"]
                }).sort_values(
                    "Probability",
                    ascending=False
                )

                st.markdown("**Class Probability Distribution**")

                st.bar_chart(
                    probability_df.set_index("Class")
                )

                with st.expander("View exact class scores"):

                    display_df = probability_df.copy()

                    display_df["Probability"] = (
                        display_df["Probability"] * 100
                    ).map(
                        lambda value: f"{value:.2f}%"
                    )

                    st.dataframe(
                        display_df,
                        hide_index=True,
                        use_container_width=True
                    )

            else:

                st.html("""
                <div class="panel" style="min-height:250px;">
                    <div style="font-size:36px;">⌁</div>

                    <h3>Ready for Analysis</h3>

                    <p class="small-muted">
                        Upload an image and click Analyze MRI Image.
                        Your prediction will appear here.
                    </p>
                </div>
                """)

    st.write("")
    disclaimer()


# =========================================================
# 11. MODEL INSIGHTS PAGE
# =========================================================

elif page == "Model Insights":

    page_header(
        "MODEL INFORMATION",
        "Model Insights",
        "Explore the CNN configuration and available evaluation information."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Architecture",
            "CNN",
            "Convolutional Neural Network"
        )

    with col2:
        metric_card(
            "Input Shape",
            "224 × 224 × 3",
            "Height × Width × RGB"
        )

    with col3:
        metric_card(
            "Output Classes",
            str(len(class_names)),
            "Classification categories"
        )

    st.write("")

    st.markdown("### Classification Categories")

    class_cols = st.columns(4)

    for column, class_name in zip(class_cols, class_names):

        with column:
            metric_card(
                "Dataset Class",
                pretty_class(class_name),
                "CNN output category"
            )

    st.write("")
    st.markdown("### Evaluation Metrics")

    if metrics:

        st.json(metrics, expanded=True)

    else:

        st.info(
            "No metrics.json file was found. "
            "Add your evaluation metrics to display them here."
        )

    st.markdown("### Model File")

    if model_ready:
        st.success("brain_tumor_cnn.keras loaded successfully.")
    else:
        st.error("Model could not be loaded.")

    disclaimer()


# =========================================================
# 12. ABOUT PAGE
# =========================================================

elif page == "About":

    page_header(
        "ABOUT THE PROJECT",
        "Built with Deep Learning",
        "An educational brain MRI classification project "
        "demonstrating a CNN inference workflow."
    )

    st.html("""
    <div class="panel">

        <h3>Project Overview</h3>

        <p style="color:#a9bbce;line-height:1.8;">
            BrainScan AI uses a previously trained Convolutional
            Neural Network to classify brain MRI images.

            Uploaded images are converted to RGB, resized to the
            expected input dimensions, and passed to the model
            for classification.
        </p>

        <hr>

        <h3>Technology Stack</h3>

        <p style="color:#a9bbce;line-height:2;">
            <strong style="color:#27d3c2;">Python</strong> — Application logic<br>
            <strong style="color:#27d3c2;">TensorFlow / Keras</strong> — CNN model<br>
            <strong style="color:#27d3c2;">Streamlit</strong> — Web interface<br>
            <strong style="color:#27d3c2;">Pillow</strong> — Image processing<br>
            <strong style="color:#27d3c2;">NumPy / Pandas</strong> — Prediction processing
        </p>

        <hr>

        <h3>Model Categories</h3>

        <p style="color:#a9bbce;">
            Glioma · Meningioma · No Tumor · Pituitary
        </p>

    </div>
    """)

    st.write("")

    st.markdown("### Recent Prediction History")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            hide_index=True,
            use_container_width=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download History (CSV)",
            data=csv_data,
            file_name="brainscan_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Session History"):

            st.session_state.prediction_history = []
            st.session_state.last_result = None
            st.rerun()

    else:

        st.info("No predictions have been made in this session.")

    disclaimer()


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("---")

st.html("""
<div style="
    text-align:center;
    color:#71869d;
    font-size:11px;
    padding:10px;
">
    BrainScan AI · CNN-Based MRI Classification · Educational Use Only
</div>
""")
