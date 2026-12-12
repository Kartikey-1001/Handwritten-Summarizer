import hashlib
from io import BytesIO
import os
import shutil
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps

from ocr.pdf_utils import pdf_page_count_from_bytes, pdf_page_preview, pdf_to_images
from rag.ingest import ingest
from rag.summarize import summarize_notes


st.set_page_config(
    page_title="Handwritten Notes Summarizer",
    page_icon="📝",
    layout="centered",
)
load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
IMAGE_DIR = DATA_DIR / "images"
MAX_UPLOAD_MB = 25
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "40"))

st.markdown(
    """
    <style>
      .stApp { background: radial-gradient(ellipse at 50% 0%, #1a2740 0%, #0b1020 58rem); }
      [data-testid="stHeader"] { background: rgba(11, 16, 32, .88); }
      [data-testid="stSidebar"] { background: #101829; }
      [data-testid="stAppViewContainer"] { color: #eef2ff; }
      [data-testid="stCaptionContainer"] { color: #aab6cc; }
      [data-testid="stMarkdownContainer"] p { color: #d0d8e8; }
      h1, h2, h3 { color: #f4f6ff !important; }
      [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #6678a5;
        border-radius: 14px;
        background: #121b2e;
        color: #eef2ff;
      }
      [data-testid="stFileUploaderDropzone"]:hover { border-color: #93a4ff; }
      [data-testid="stFileUploaderDropzone"] button {
        color: #f4f6ff; background: #263653; border: 1px solid #526589;
      }
      [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {
        min-height: 2.6rem; border-radius: 10px; color: #f5f7ff;
        background: #263653; border: 1px solid #526589;
      }
      [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
        color: #ffffff; border-color: #a0aeff; background: #35466a;
      }
      [data-testid="stButton"] button[kind="primary"],
      [data-testid="stBaseButton-primary"] {
        min-height: 2.9rem; color: #10162a; background: #aebaff;
        border-color: #aebaff; font-weight: 700;
      }
      [data-testid="stButton"] button[kind="primary"]:hover,
      [data-testid="stBaseButton-primary"]:hover {
        color: #080d1b; background: #c5cdff; border-color: #c5cdff;
      }
      [data-testid="stButton"] button:disabled {
        color: #a6b0c4; background: #263044; border-color: #39465c;
        opacity: 1;
      }
      [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: #2c3952 !important; background: rgba(18, 27, 46, .78);
      }
      [data-testid="stAlert"] { border-radius: 12px; }
      .eyebrow { color: #aebaff; font-size: .78rem; font-weight: 700;
                 letter-spacing: .12em; text-transform: uppercase; }
      .subtle { color: #aab6cc !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def clear_working_files() -> None:
    for directory in (UPLOAD_DIR, IMAGE_DIR):
        shutil.rmtree(directory, ignore_errors=True)


with st.sidebar:
    st.markdown("## 📝 Notes Summarizer")
    st.caption("Turn handwritten pages into clear study guides.")
    st.divider()
    st.markdown("### Upload limits")
    st.caption(f"File size: up to {MAX_UPLOAD_MB} MB")
    st.caption(f"PDF length: up to {MAX_PDF_PAGES} pages")
    st.caption("Supported: PDF, PNG, JPG, JPEG")
    st.divider()
    if st.button("Clear temporary files", width="stretch"):
        clear_working_files()
        st.session_state.pop("summary", None)
        st.session_state.pop("upload_fingerprint", None)
        st.success("Temporary files cleared.")

st.markdown('<div class="eyebrow">OCR · AI STUDY GUIDE</div>', unsafe_allow_html=True)
st.title("Make your notes easier to study")
st.markdown(
    '<p class="subtle">Upload handwritten notes to get a clear, explanatory study guide '
    "with the key ideas, terms, and steps organized for review.</p>",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.subheader("1. Choose your notes")
    uploaded_file = st.file_uploader(
        "Drop a PDF or image here, or browse your files",
        type=["pdf", "png", "jpg", "jpeg"],
        help=f"Maximum file size: {MAX_UPLOAD_MB} MB.",
        label_visibility="collapsed",
    )

    uploaded_bytes = None
    upload_fingerprint = None
    if uploaded_file:
        uploaded_bytes = uploaded_file.getvalue()
        upload_fingerprint = hashlib.sha256(
            uploaded_file.name.encode("utf-8") + b"\0" + uploaded_bytes
        ).hexdigest()
        if st.session_state.get("upload_fingerprint") != upload_fingerprint:
            clear_working_files()
            st.session_state.pop("summary", None)
            st.session_state["upload_fingerprint"] = upload_fingerprint

        col_file, col_size = st.columns([3, 1])
        col_file.markdown(f"**{Path(uploaded_file.name).name}**")
        col_size.caption(f"{uploaded_file.size / (1024 * 1024):.1f} MB")

        too_large = uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024
        missing_key = not os.environ.get("GOOGLE_API_KEY")
        if too_large:
            st.warning(f"This file exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        elif missing_key:
            st.info("Add GOOGLE_API_KEY to your local .env file to generate a study guide.")

        can_generate = not too_large and not missing_key
    else:
        can_generate = False

    generate_clicked = st.button(
        "Generate study guide",
        type="primary",
        width="stretch",
        disabled=not can_generate,
    )

if uploaded_file and uploaded_bytes is not None:
    is_pdf = Path(uploaded_file.name).suffix.lower() == ".pdf"
    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.caption(f"Preview is unavailable for files over {MAX_UPLOAD_MB} MB.")
    elif st.checkbox("Preview uploaded file", key=f"preview_{upload_fingerprint}"):
        if is_pdf:
            try:
                page_count = pdf_page_count_from_bytes(uploaded_bytes)
                page_key = f"pdf_preview_page_{upload_fingerprint}"
                if page_key not in st.session_state:
                    st.session_state[page_key] = 1

                previous_col, page_col, next_col = st.columns([1, 4, 1])
                with previous_col:
                    if st.button(
                        "‹",
                        key=f"pdf_previous_{upload_fingerprint}",
                        disabled=st.session_state[page_key] <= 1,
                        help="Previous page",
                        width="stretch",
                    ):
                        st.session_state[page_key] -= 1
                with next_col:
                    if st.button(
                        "›",
                        key=f"pdf_next_{upload_fingerprint}",
                        disabled=st.session_state[page_key] >= page_count,
                        help="Next page",
                        width="stretch",
                    ):
                        st.session_state[page_key] += 1

                selected_page = st.session_state[page_key]
                page_col.markdown(
                    f"<div style='text-align:center;padding:.45rem 0'>"
                    f"Page <b>{selected_page}</b> of {page_count}</div>",
                    unsafe_allow_html=True,
                )

                rotation_key = (
                    f"pdf_rotation_{upload_fingerprint}_{selected_page}"
                )
                if rotation_key not in st.session_state:
                    st.session_state[rotation_key] = 0
                rotate_left, rotate_right = st.columns(2)
                with rotate_left:
                    if st.button(
                        "↶ Rotate 90°",
                        key=f"rotate_left_{upload_fingerprint}_{selected_page}",
                        width="stretch",
                    ):
                        st.session_state[rotation_key] = (
                            st.session_state[rotation_key] + 90
                        ) % 360
                with rotate_right:
                    if st.button(
                        "↷ Rotate 90°",
                        key=f"rotate_right_{upload_fingerprint}_{selected_page}",
                        width="stretch",
                    ):
                        st.session_state[rotation_key] = (
                            st.session_state[rotation_key] - 90
                        ) % 360

                page_image = pdf_page_preview(uploaded_bytes, int(selected_page))
                if st.session_state[rotation_key]:
                    page_image = page_image.rotate(
                        st.session_state[rotation_key], expand=True
                    )
                st.image(
                    page_image,
                    caption=f"Page {selected_page} of {page_count}",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not preview this PDF: {exc}")
        else:
            try:
                with Image.open(BytesIO(uploaded_bytes)) as source_image:
                    preview_image = ImageOps.exif_transpose(source_image).copy()
                st.image(
                    preview_image,
                    caption=Path(uploaded_file.name).name,
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not preview this image: {exc}")

if generate_clicked and uploaded_file and uploaded_bytes is not None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    clear_working_files()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(uploaded_file.name).name
    file_path = UPLOAD_DIR / safe_name
    status = st.status("Preparing your notes…", expanded=True)
    try:
        file_path.write_bytes(uploaded_bytes)
        if file_path.suffix.lower() == ".pdf":
            status.update(label="Rendering PDF pages…")
            rendered_pages = pdf_to_images(file_path, IMAGE_DIR)
            for page_number, page_path in enumerate(rendered_pages, start=1):
                rotation = st.session_state.get(
                    f"pdf_rotation_{upload_fingerprint}_{page_number}", 0
                )
                if rotation:
                    with Image.open(page_path) as page_image:
                        rotated_page = page_image.rotate(rotation, expand=True)
                    rotated_page.save(page_path, format="PNG")
        else:
            shutil.copy2(file_path, IMAGE_DIR / safe_name)

        status.update(label="Reading handwriting and indexing the notes…")
        vectorstore = ingest(IMAGE_DIR)
        status.update(label="Writing your study guide…")
        summary = summarize_notes(vectorstore)
        st.session_state["summary"] = summary
        status.update(label="Study guide ready", state="complete", expanded=False)
    except Exception as exc:
        status.update(label="Could not finish processing", state="error", expanded=True)
        st.error(f"Could not process this upload: {exc}")
    finally:
        clear_working_files()

if st.session_state.get("summary"):
    st.divider()
    st.markdown('<div class="eyebrow">YOUR RESULTS</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader("Study guide")
        st.markdown(st.session_state["summary"])
        st.download_button(
            "Download study guide",
            data=st.session_state["summary"],
            file_name="study-guide.md",
            mime="text/markdown",
            width="stretch",
        )
