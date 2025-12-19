from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

VECTORSTORE_DIR = "vectorstore"


def summarize_notes():

    embeddings = HuggingFaceEmbeddings(             # 1. Load embeddings
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    db = FAISS.load_local(                      # 2️. Load vector store
        VECTORSTORE_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(search_kwargs={"k": 5})


    docs = retriever.invoke("Summarize the handwritten notes")         # 3️. Retrieve OCR text
    context = "\n".join(doc.page_content for doc in docs)


    llm = ChatGoogleGenerativeAI(                   # 4️. Gemini model 
        model="gemini-2.5-flash",
        temperature=0
    )


    prompt = PromptTemplate(                    # 5️. OCR-aware prompt 
        input_variables=["context"],
        template="""
You are an expert at understanding noisy OCR text extracted from handwritten notes.

The text below comes from scanned handwritten pages and may contain:
- spelling mistakes
- broken words
- random symbols
- missing punctuation
- OCR hallucinations

Your task:
1. Ignore obvious OCR noise and garbage symbols.
2. Reconstruct the intended meaning.
3. Summarize the content clearly and concisely.
4. Use simple language suitable for study notes.
5. Use bullet points where appropriate.

DO NOT repeat OCR errors.
DO NOT mention OCR or scanning.
DO NOT try to guess unreadable parts — just skip them.

Handwritten OCR text:
{context}

Clean, structured summary:
"""
    )

    response = llm.invoke(prompt.format(context=context))
    return response.content
