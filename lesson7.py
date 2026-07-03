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

# Step 3: Embed all chunks
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=chunks
)
chunk_embeddings = np.array([e.values for e in result.embeddings]).astype("float32")

# Step 4: Build FAISS index
dimension = chunk_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(chunk_embeddings)

# Step 5: Embed the question and retrieve top chunks
question = "What does the finally block do?"
q_result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[question]
)
question_embedding = np.array([q_result.embeddings[0].values]).astype("float32")

k = 3
distances, indices = index.search(question_embedding, k)
retrieved_chunks = [chunks[idx] for idx in indices[0]]

# Step 6 (NEW): Build a prompt using retrieved chunks, ask Gemini to answer
context = "\n\n".join(retrieved_chunks)

prompt = f"""Answer the question using ONLY the context below. 
If the answer isn't in the context, say "I don't know based on the given document."

Context:
{context}

Question: {question}

Answer:"""

response = client.models.generate_content(
    model="gemini-flash-latest",
    contents=prompt
)

print("Question:", question)
print("\nAnswer:\n", response.text)