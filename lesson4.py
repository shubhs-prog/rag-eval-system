import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

# A couple of sample texts to compare
text1 = "The finally block runs cleanup code."
text2 = "Cleanup actions happen in the finally section."
text3 = "I love eating pizza on weekends."

# Get embeddings for each piece of text
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[text1, text2, text3]
)

for i, embedding in enumerate(result.embeddings):
    print(f"Text {i+1} embedding (first 5 numbers): {embedding.values[:5]}")
    print(f"Length of embedding: {len(embedding.values)}\n")