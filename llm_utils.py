import json
import os
import httpx
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


def analyze_pitch_deck(deck_text: str) -> dict:
    """
    Use an LLM (Groq) to extract revenue, users, funding ask, and flag inconsistencies.
    Raises ValueError if GROQ_API_KEY is not set.
    """
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is not set. Please add it to your .env file.")

    client = Groq(api_key=api_key, http_client=httpx.Client())

    prompt = f"""
You are a startup analyst. Read the following pitch deck text and extract:
1. Revenue (e.g., ARR, MRR, or total revenue mentioned)
2. Users (e.g., total users, MAU, DAU, customers)
3. Funding Ask (how much money they are raising and at what stage)
4. Inconsistencies (any conflicting numbers, dates, or claims across different slides)

Return ONLY valid JSON with these exact keys:
- "revenue": string or list of strings
- "users": string or list of strings
- "funding_ask": string
- "inconsistencies": list of strings (empty list if none found)

Pitch Deck Text:
{deck_text}
"""

    model = os.getenv("GROQ_MODEL")
    if not model:
        models = client.models.list().data
        chat_models = [
            m.id for m in models
            if not any(x in m.id.lower() for x in ("whisper", "tts", "guard", "embed"))
        ]
        if not chat_models:
            raise RuntimeError("No chat models available for this Groq API key.")
        model = chat_models[0]

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )

    content = response.choices[0].message.content
    return json.loads(content)
