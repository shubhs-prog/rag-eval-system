import os
from dotenv import load_dotenv
from google import genai
import numpy as np
import faiss
from pypdf import PdfReader

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# Step 1: Extract text from PDF
reader = PdfReader("016. Exception Handling in Python - Web_copy.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

# Step 2: Chunk the text
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = chunk_text(full_text)
print(f"Total chunks: {len(chunks)}")

# Step 3: Embed all chunks at once
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=chunks
)
chunk_embeddings = np.array([e.values for e in result.embeddings]).astype("float32")

# Step 4: Build a FAISS index and add our chunk embeddings
dimension = chunk_embeddings.shape[1]  # should be 3072
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)
print(f"FAISS index built with {index.ntotal} chunks")

# Step 5: Embed a question, then search FAISS for the closest chunks
question = "What does the finally block do?"
q_result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[question]
)
question_embedding = np.array([q_result.embeddings[0].values]).astype("float32")

k = 3  # how many top matches to return
distances, indices = index.search(question_embedding, k)

print(f"\nQuestion: {question}\n")
print("Top matching chunks:\n")
for rank, idx in enumerate(indices[0]):
    print(f"--- Match {rank+1} (distance: {distances[0][rank]:.4f}) ---")
    print(chunks[idx])
    print()