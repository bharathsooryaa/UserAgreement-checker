import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load .env file
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
print(f"Loaded API key: {api_key[:8]}...{api_key[-4:] if len(api_key) > 8 else ''}")
print(f"Loaded GEMINI_MODEL: '{model_name}'")

if not api_key:
    print("Error: No GEMINI_API_KEY found in .env")
    exit(1)

try:
    print(f"Initializing ChatGoogleGenerativeAI with model '{model_name}'...")
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.1
    )
    print("Sending test invocation...")
    res = llm.invoke("Hi! Respond with 'Success' if you can read this.")
    print(f"Response content: {res.content}")
    print(f"Response type: {type(res.content)}")
except Exception as e:
    print(f"Error during test: {e}")
