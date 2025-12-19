from pathlib import Path
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from ocr.ocr import extract_text


DB_DIR = Path("vectorstore")


def ingest(image_dir: Path):

    print("Starting ingestion...")

    texts = extract_text(image_dir)

    if not texts:
        raise ValueError("No text extracted from images")

    documents = [
        Document(page_content=text, metadata={"source": "ocr"})
        for text in texts
    ]

    print(f"Number of documents created: {len(documents)}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(documents, embeddings)

    DB_DIR.mkdir(exist_ok=True)
    db.save_local(DB_DIR)

    print("Ingestion completed successfully.")
    print(f"Vector store saved to: {DB_DIR}")
