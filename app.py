import streamlit as st
import os
from dotenv import load_dotenv
from google import genai
import numpy as np
import faiss
from pypdf import PdfReader
import json

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

st.set_page_config(page_title="RAG Chatbot with Evaluation", layout="wide")
st.title("📄 RAG Chatbot with Evaluation Dashboard")

# ---- Helper functions ----
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def build_index(chunks):
    result = client.models.embed_content(model="gemini-embedding-001", contents=chunks)
    embeddings = np.array([e.values for e in result.embeddings]).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

def retrieve(question, chunks, index, k=3):
    q_result = client.models.embed_content(model="gemini-embedding-001", contents=[question])
    q_embedding = np.array([q_result.embeddings[0].values]).astype("float32")
    distances, indices = index.search(q_embedding, k)
    return [chunks[i] for i in indices[0]]

def generate_answer(question, context):
    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on the given document."

Context:
{context}

Question: {question}

Answer:"""
    response = client.models.generate_content(model="gemini-flash-latest", contents=prompt)
    return response.text

def evaluate_answer(question, context, answer):
    eval_prompt = f"""You are an evaluation system for a RAG chatbot.
Score the answer on two metrics, each from 0 to 10:
1. Relevance: Does the context actually relate to the question?
2. Faithfulness: Does the answer ONLY use information from the context?

Context:
{context}

Question: {question}

Answer:
{answer}

Respond ONLY in this exact JSON format:
{{"relevance": <score>, "faithfulness": <score>, "reasoning": "<short explanation>"}}
"""
    eval_response = client.models.generate_content(model="gemini-flash-latest", contents=eval_prompt)
    text = eval_response.text.strip().replace("```json", "").replace("```", "")
    return json.loads(text)

# ---- Streamlit UI ----
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    if "chunks" not in st.session_state or st.session_state.get("filename") != uploaded_file.name:
        with st.spinner("Reading and indexing PDF..."):
            reader = PdfReader(uploaded_file)
            full_text = ""
            for page in reader.pages:
                full_text += page.extract_text()

            chunks = chunk_text(full_text)
            index = build_index(chunks)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.filename = uploaded_file.name

        st.success(f"Indexed {len(st.session_state.chunks)} chunks from {uploaded_file.name}")

    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("Retrieving and generating answer..."):
            retrieved_chunks = retrieve(question, st.session_state.chunks, st.session_state.index)
            context = "\n\n".join(retrieved_chunks)
            answer = generate_answer(question, context)
            scores = evaluate_answer(question, context, answer)

        st.subheader("Answer")
        st.write(answer)

        col1, col2 = st.columns(2)
        col1.metric("Relevance", f"{scores['relevance']}/10")
        col2.metric("Faithfulness", f"{scores['faithfulness']}/10")
        st.caption(f"Reasoning: {scores['reasoning']}")

        with st.expander("View retrieved chunks"):
            for i, chunk in enumerate(retrieved_chunks):
                st.markdown(f"**Chunk {i+1}:**")
                st.text(chunk)