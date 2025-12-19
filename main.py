from rag.ingest import ingest
from rag.summarize import summarize_notes

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)


if __name__ == "__main__":
    ingest()
    print("\n Handwritten Notes Summary:\n")
    print(summarize_notes())
