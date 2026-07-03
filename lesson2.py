from pypdf import PdfReader

reader = PdfReader("016. Exception Handling in Python - Web_copy.pdf")

full_text = ""
for page in reader.pages:
    full_text += page.extract_text()

# Step 3: Print it out
print(full_text)
print(f"\n\nTotal characters extracted: {len(full_text)}")