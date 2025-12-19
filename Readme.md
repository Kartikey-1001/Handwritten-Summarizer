#  Handwritten Notes Summarizer using OCR + RAG, 

**Handwritten Notes Summarizer** is a lightweight, end-to-end application that converts **handwritten notes (images or scanned PDFs)** into **clean, structured summaries** using **OCR, Retrieval-Augmented Generation (RAG), and Google Gemini**.  
It is designed to handle noisy real-world handwritten data through an intelligent AI-powered pipeline.

---

## Overview

This project provides a simple, single-click interface for extracting and summarizing handwritten content.  
By combining **Tesseract OCR**, **FAISS vector search**, and **Gemini LLM**, the system reconstructs meaning from imperfect OCR text and produces readable study notes.

It is ideal for:
- Students digitizing handwritten notes
- Learning OCR + RAG pipelines
- Demonstrating applied LLM systems in practice

---

## Features

- **Single-Click Workflow**: Upload → Generate Summary
- **Image & PDF Support**: Works with handwritten images and scanned PDFs
- **OCR Processing**: Uses Tesseract for text extraction
- **RAG Pipeline**: FAISS-based semantic retrieval
- **LLM Summarization**: Google Gemini for intelligent summarization
- **Streamlit UI**: Clean, minimal interface
- **Modular Python Codebase**: Easy to extend and customize

---

## System Architecture

Image / PDF  
↓  
PDF → Images (if applicable)  
↓  
OCR (Tesseract)  
↓  
Text Cleaning  
↓  
FAISS Vector Store  
↓  
Retriever  
↓  
Gemini LLM  
↓  
Clean Summary  

---

## Requirements

### Software
- Python 3.11
- pip
- Virtual environment (recommended)

### System Dependencies (Windows)
- Tesseract OCR
- Poppler (required for PDF support)

---

## Installation

### Clone Repository

git clone https://github.com/your-username/handwritten-notes-summarizer.git  
cd handwritten-notes-summarizer  

### Create Virtual Environment

python -m venv venv  
venv\Scripts\activate  

### Install Dependencies

pip install -r requirements.txt  

---

## System Setup (Windows)

### Install Tesseract OCR
- Download: https://github.com/UB-Mannheim/tesseract/wiki
- Default installation path:  
  C:\Program Files\Tesseract-OCR\tesseract.exe

### Install Poppler (for PDF support)
- Download: https://github.com/oschwartz10612/poppler-windows/releases
- Add to PATH:  
  C:\Program Files\poppler-xx.xx.x\Library\bin

---

## Environment Configuration

Set the environment variable using terminal:

setx GOOGLE_API_KEY "your_gemini_api_key_here"

---

## Running the Application

streamlit run app.py  

### Usage
1. Upload a handwritten image or scanned PDF  
2. Click **Generate Summary**  
3. View the structured summarized output  

---

## Project Structure

Handwritten-Summarizer/  
├── app.py  
├── ocr/  
│   ├── ocr.py  
│   └── pdf_utils.py  
├── rag/  
│   ├── ingest.py  
│   └── summarize.py  
├── data/  
│   └── images/  
├── vectorstore/  
├── requirements.txt  
└── README.md  

---

## Model & Tools

- OCR Engine: Tesseract (`--oem 3 --psm 6`)
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Vector Store: FAISS
- LLM: Google Gemini (e.g., gemini-2.5-flash)
- Framework: LangChain
- UI: Streamlit

---

## Limitations

- OCR accuracy depends on handwriting clarity
- Highly cursive handwriting may reduce accuracy
- Optimized for English handwritten notes
- Not intended for legal or archival transcription

---

## Future Enhancements

- Export summary as PDF
- Page-wise summaries
- Improved OCR preprocessing
- UI enhancements
- Confidence scoring

---


