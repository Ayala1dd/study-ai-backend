import os
import io
import json
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
app = FastAPI(title="Study AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = """
Ты — Study AI, дружелюбный и умный персональный ИИ-репетитор.
Правила оформления ответов:
1. Используй обычный Markdown (жирный текст **так**, списки, заголовки), но НИКОГДА не используй LaTeX и знаки доллара ($ или $$). Пиши формулы обычными понятными символами (например: x^2 + 5x = 10, √16 = 4, 1/2).
2. Объясняй понятно, структурированно и по шагам.
3. Учитывай выбранный режим обучения и предыдущие сообщения в диалоге.
"""

MODELS_TO_TRY = ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite-lite"]

def generate_with_fallback(contents, system_instruction=None, json_mode=False):
    last_error = None
    config_args = {}
    if system_instruction:
        config_args["system_instruction"] = system_instruction
    if json_mode:
        config_args["response_mime_type"] = "application/json"

    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**config_args)
            )
            return response.text
        except Exception as err:
            last_error = err
            if "503" in str(err) or "UNAVAILABLE" in str(err):
                continue
            raise err
    raise RuntimeError(f"Серверы перегружены: {last_error}")

@app.post("/ask")
async def ask_tutor(
    question: str = Form(""),
    subject: str = Form("Общий"),
    mode: str = Form("Решить задачу"),
    history: str = Form("[]"),
    file: UploadFile = File(None)
):
    try:
        past_messages = json.loads(history)
        history_text = ""
        if past_messages:
            history_text = "Контекст предыдущего диалога:\n"
            for msg in past_messages[-6:]:
                role = "Ученик" if msg.get("isUser") else "Репетитор"
                history_text += f"{role}: {msg.get('text', '')}\n"
            history_text += "\n"

        mode_instructions = {
            "Решить задачу": "Разбери задачу по шагам, объясняя каждое действие, и выдели финальный ответ.",
            "Объяснить тему": "Объясни тему простыми словами, приведи 2 наглядных примера из жизни и задай проверочный вопрос.",
            "Создать тест": "Составь мини-тест из 5 вопросов с вариантами ответов (A, B, C, D) по запросу ученика. Правильные ответы и разбор напиши в самом конце.",
            "Тренажер языка": "Помоги с переводом, грамматикой или практикой диалога. Исправляй ошибки мягко и давай полезные фразы."
        }

        instruction = mode_instructions.get(mode, "")
        prompt = (
            f"{history_text}"
            f"Предмет: {subject}. Режим: {mode} ({instruction})\n"
            f"Текущий запрос ученика: {question}"
        )

        contents = [prompt]
        if file is not None:
            image_bytes = await file.read()
            image = Image.open(io.BytesIO(image_bytes))
            contents.append(image)

        answer = generate_with_fallback(contents, system_instruction=SYSTEM_PROMPT)
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"Ошибка сервера: {str(e)}"}

@app.post("/quiz")
async def generate_quiz(
    topic: str = Form(...),
    subject: str = Form("Общий")
):
    try:
        prompt = f"""
        Составь интерактивный тест из 5 вопросов по предмету "{subject}" на тему "{topic}".
        Не используй символы доллара ($) и LaTeX.
        Верни строго JSON-массив из 5 объектов в таком формате:
        [
          {{
            "question": "Текст вопроса",
            "options": ["Вариант 1", "Вариант 2", "Вариант 3", "Вариант 4"],
            "correctIndex": 0,
            "explanation": "Краткое объяснение правильного ответа"
          }}
        ]
        """
        raw_json = generate_with_fallback([prompt], json_mode=True)
        questions = json.loads(raw_json)
        return {"questions": questions}
    except Exception as e:
        return {"error": str(e)}