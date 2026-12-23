import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("[!] Error: GEMINI_API_KEY not found in your .env file.")
    sys.exit(1)

# Initialize client
client = genai.Client()

# Models from your active AI Studio catalog, ordered by speed and availability
candidate_models = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]

prompt = "Explain why the sky is blue in two sentences."

for model in candidate_models:
    try:
        print(f"[*] Requesting via {model}...")
        response = client.models.generate_content_stream(
            model=model,
            contents=prompt,
        )

        print("\n--- Response ---")
        for chunk in response:
            print(chunk.text, end="", flush=True)
        print("\n----------------\n")
        break  # Exit once a successful response streams

    except APIError as e:
        print(f"[!] {model} returned error ({e.code}). Trying fallback...")
    except Exception as e:
        print(f"[!] Unexpected error with {model}: {e}")