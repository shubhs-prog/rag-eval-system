# RAG Document Chatbot with Evaluation Dashboard

A Python-based AI application that lets users upload any PDF and ask natural language questions about it, powered by a Retrieval-Augmented Generation (RAG) pipeline with a built-in evaluation system.

## Features
- Upload any PDF and ask questions about it
- Semantic search using FAISS vector store
- Answer generation using Google Gemini API
- Automatic evaluation of answers (Relevance & Faithfulness scores)
- Interactive Streamlit web interface

## Tech Stack
Python, Google Gemini API, FAISS, Streamlit, pypdf, LangChain concepts

## How it works
1. PDF is parsed and split into overlapping chunks
2. Each chunk is converted to embeddings using Gemini
3. User question is embedded and matched against chunks via FAISS
4. Top matching chunks are sent to Gemini to generate a grounded answer
5. A second LLM call evaluates the answer quality automatically

## Setup
1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Gemini API key to `.env`: `GEMINI_API_KEY=your_key_here`
4. Run: `streamlit run app.py`
