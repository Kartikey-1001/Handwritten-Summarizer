import shutil
from pathlib import Path
import streamlit as st

from ocr.pdf_utils import pdf_to_images
from rag.ingest import ingest
from rag.summarize import summarize_notes


DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
IMAGE_DIR = DATA_DIR / "images"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

st.sidebar.header(" Maintenance")

if st.sidebar.button(" Clear uploads"):
    try:
        if UPLOAD_DIR.exists():
            shutil.rmtree(UPLOAD_DIR)
        if IMAGE_DIR.exists():
            shutil.rmtree(IMAGE_DIR)

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)

        st.sidebar.success("Uploads and images cleared successfully")

    except Exception as e:
        st.sidebar.error(f"Failed to clear data: {e}")


st.set_page_config(page_title="Handwritten Notes Summarizer")

st.title(" Handwritten Notes Summarizer")

uploaded_file = st.file_uploader(
    "Upload handwritten notes (PDF or Images)",
    type=["pdf", "png", "jpg", "jpeg"],
)

if uploaded_file and st.button(" Generate Summary"):

    #Cleanup old images safely 
    if IMAGE_DIR.exists():
        shutil.rmtree(IMAGE_DIR, ignore_errors=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with st.spinner("Processing file..."):

        #Save uploaded file
        file_path = UPLOAD_DIR / uploaded_file.name

        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        # PDF → Images 
        if file_path.suffix.lower() == ".pdf":
            pdf_to_images(file_path, IMAGE_DIR)
        else:
            shutil.copy(file_path, IMAGE_DIR / file_path.name)

        # OCR + Vector Store
        ingest(IMAGE_DIR)

        #Generate Summary
        summary = summarize_notes()

    st.success("Summary generated successfully!")
    st.subheader(" Summary")
    st.write(summary)
