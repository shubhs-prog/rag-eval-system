import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads the .env file and loads variables

api_key = os.getenv("GEMINI_API_KEY")  # fetch the key safely

client = genai.Client(api_key=api_key)


response = client.models.generate_content(
    model="gemini-flash-latest",
    contents="What is machine learning in 2 lines?"
)

print(response.text)