import os
from pathlib import Path
from functools import lru_cache

# Resolve model downloads/cache inside the project data directory. This avoids
# permission and stale-snapshot issues in a user-level Hugging Face cache.
PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_DIR / "data" / "huggingface"))

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ocr.ocr import extract_text


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


@lru_cache(maxsize=1)
def _get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def ingest(image_dir: Path):
    """OCR pages, split them into traceable chunks, and build an in-memory index."""
    page_texts = extract_text(image_dir)
    if not page_texts:
        raise ValueError("No readable text was found. Check the image quality and try again.")

    pages = [
        Document(
            page_content=text,
            metadata={"source": source, "page": page_number},
        )
        for source, page_number, text in page_texts
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("No readable text was found in the uploaded pages.")

    vectorstore = FAISS.from_documents(chunks, _get_embeddings())
    return vectorstore
