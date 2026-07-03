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

# ---- Steps 1-5 same as before: extract, chunk, embed, FAISS, retrieve ----
reader = PdfReader("016. Exception Handling in Python - Web_copy.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = chunk_text(full_text)

result = client.models.embed_content(model="gemini-embedding-001", contents=chunks)
chunk_embeddings = np.array([e.values for e in result.embeddings]).astype("float32")

dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)

question = "What does the finally block do?"
q_result = client.models.embed_content(model="gemini-embedding-001", contents=[question])
question_embedding = np.array([q_result.embeddings[0].values]).astype("float32")

k = 3
distances, indices = index.search(question_embedding, k)
retrieved_chunks = [chunks[idx] for idx in indices[0]]
context = "\n\n".join(retrieved_chunks)

prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know based on the given document."

Context:
{context}

Question: {question}

Answer:"""

response = client.models.generate_content(model="gemini-flash-latest", contents=prompt)
answer = response.text

# ---- NEW: Step 6 - Evaluate the answer ----
def evaluate_answer(question, context, answer):
    eval_prompt = f"""You are an evaluation system for a RAG chatbot. 
Score the answer on two metrics, each from 0 to 10:

1. Relevance: Does the context actually relate to the question?
2. Faithfulness: Does the answer ONLY use information from the context, without making anything up?

Context:
{context}

Question: {question}

Answer:
{answer}

Respond ONLY in this exact JSON format, nothing else:
{{"relevance": <score>, "faithfulness": <score>, "reasoning": "<short explanation>"}}
"""
    eval_response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=eval_prompt
    )
    # Clean up response in case it has markdown formatting
    text = eval_response.text.strip().replace("```json", "").replace("```", "")
    return json.loads(text)

scores = evaluate_answer(question, context, answer)

# ---- Print everything ----
print("Question:", question)
print("\nAnswer:\n", answer)
print("\n--- Evaluation ---")
print(f"Relevance: {scores['relevance']}/10")
print(f"Faithfulness: {scores['faithfulness']}/10")
print(f"Reasoning: {scores['reasoning']}")