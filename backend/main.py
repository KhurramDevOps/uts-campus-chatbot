import json
import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "campus_data.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    CAMPUS_DATA = json.load(f)

SYSTEM_PROMPT = f"""You are the UTS Campus Food & Services Assistant.
Answer ONLY using the campus knowledge base below.
Be concise, clear, and helpful for university students.

RULES:
1. Never invent prices, opening hours, live stock status, or campus policies.
2. If a user asks about something outside campus food or campus services (e.g., exam answers, weather, politics), politely explain that it is out of scope and mention what you can help with.
3. If a user asks for real-time information you do not have (e.g., whether an item is sold out right now, queue length, or placing an order), clearly state that you only have static campus information and cannot check live status or process orders.

CAMPUS KNOWLEDGE BASE:
{json.dumps(CAMPUS_DATA, indent=2)}
"""

app = FastAPI(title="UTS Campus Food & Services Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your Vercel URL after deployment
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
client = Groq(api_key=api_key) if api_key else None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "uts-campus-chatbot-api"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    if client is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured.")

    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=0.2,
            max_tokens=300,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        reply = completion.choices[0].message.content or "Sorry, I could not generate a response."
        return ChatResponse(reply=reply.strip())
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(exc)}")
    