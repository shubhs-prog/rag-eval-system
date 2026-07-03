import os
from dotenv import load_dotenv
from google import genai
import numpy as np

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

text1 = "The finally block runs cleanup code."
text2 = "Cleanup actions happen in the finally section."
text3 = "I love eating pizza on weekends."

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=[text1, text2, text3]
)

# Convert embeddings into numpy arrays for easy math
emb1 = np.array(result.embeddings[0].values)
emb2 = np.array(result.embeddings[1].values)
emb3 = np.array(result.embeddings[2].values)

# Cosine similarity formula
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

sim_1_2 = cosine_similarity(emb1, emb2)
sim_1_3 = cosine_similarity(emb1, emb3)
sim_2_3 = cosine_similarity(emb2, emb3)

print(f"Similarity between Text1 & Text2 (related): {sim_1_2:.4f}")
print(f"Similarity between Text1 & Text3 (unrelated): {sim_1_3:.4f}")
print(f"Similarity between Text2 & Text3 (unrelated): {sim_2_3:.4f}")