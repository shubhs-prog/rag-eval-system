from pypdf import PdfReader

# Step 1: Extract text (same as Lesson 2)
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
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap  # move forward, but overlap a bit
    return chunks

chunks = chunk_text(full_text)

# Step 3: Inspect the result
print(f"Total chunks created: {len(chunks)}\n")
print("First chunk:\n", chunks[0])
print("\nSecond chunk:\n", chunks[1])