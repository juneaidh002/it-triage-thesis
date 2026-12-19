
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize Sarvam AI client
client = OpenAI(
    api_key=os.getenv("SARVAM_API_KEY"),
    base_url="https://api.sarvam.ai/v2"
)

MODEL_NAME = "qwen38-27b"


def generate_response(prompt: str, system_prompt: str = "You are a helpful AI assistant."):
    """Send one prompt to the configured chat model and return its reply text (small connection test)."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=2048,
            temperature=0.7
        )

        return response.choices[0].message.content

    except Exception as e:
        print(f"LLM Error: {e}")
        return None


if __name__ == "__main__":

    prompt = "Explain Retrieval Augmented Generation (RAG) with an example."

    result = generate_response(prompt)

    print("\nLLM Response:")
    print(result)
