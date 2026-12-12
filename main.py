from pathlib import Path

from rag.ingest import ingest
from rag.summarize import summarize_notes

if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    input_dir = project_dir / "data" / "images"
    vectorstore = ingest(input_dir)
    print("\nHandwritten Notes Summary:\n")
    print(summarize_notes(vectorstore))
