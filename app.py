"""Streamlit dashboard. Run:  streamlit run app.py"""
import streamlit as st

import config
from detect import load_model, run_detection
from utils.image_processing import read_image, to_png_bytes
from utils.visualization import category_counts, distribution_chart, results_table

st.set_page_config(page_title="EcoVision AI", page_icon="♻️", layout="wide")


@st.cache_resource(show_spinner="Loading the AI model...")
def get_model(use_custom: bool, modified: float):
    # "modified" makes Streamlit reload the model after you retrain it
    return load_model(use_custom)


st.title("♻️ EcoVision AI")
st.write("Upload a photo of waste to find, label and count each item.")

has_custom = config.CUSTOM_MODEL.exists()
with st.sidebar:
    st.header("Settings")
    options = ["Trained waste model", "Demo (pre-trained)"] if has_custom else ["Demo (pre-trained)"]
    use_custom = st.radio("Model", options) == "Trained waste model"
    conf = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05,
                     help="Higher means fewer but more certain detections.")

if not use_custom:
    st.warning("Demo mode: a general pre-trained model guesses the material from the "
               "object type (a bottle is counted as plastic). It cannot find cardboard. "
               "Train the waste model for real results.")

if use_custom:
    st.caption("If you are using the included model, Trash means biodegradable waste only "
               "(such as food scraps).")

upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
if upload is None:
    st.info("Upload a JPG, JPEG or PNG image to start.")
    st.stop()

try:
    image = read_image(upload.getvalue())
    modified = config.CUSTOM_MODEL.stat().st_mtime if use_custom else 0.0
    model = get_model(use_custom, modified)
    with st.spinner("Detecting waste..."):
        annotated, detections = run_detection(model, image, use_custom, conf)
    png = to_png_bytes(annotated)
except Exception as error:
    st.error(f"Could not process the image: {error}")
    st.caption("On the first run, an internet connection is needed to download the model.")
    st.stop()

left, right = st.columns(2)
left.subheader("Original image")
left.image(image, channels="BGR", width="stretch")
right.subheader("Detected waste")
right.image(annotated, channels="BGR", width="stretch")
st.download_button("Download annotated image", png, "ecovision_result.png", "image/png")

table = results_table(detections)
counts = category_counts(table)
st.metric("Total objects detected", len(table))
for column, (name, count) in zip(st.columns(len(counts)), counts.items()):
    column.metric(name, int(count))

if table.empty:
    st.info("No waste objects found. Lower the minimum confidence or try a clearer photo.")
else:
    st.subheader("Detection results")
    st.dataframe(table, width="stretch")
    st.subheader("Waste distribution")
    st.pyplot(distribution_chart(counts))
