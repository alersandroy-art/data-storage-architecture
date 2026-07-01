import os
import sys
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, cast
from uuid import uuid4

import httpx
try:
    import telebot  # type: ignore[import]
except ImportError:  # pragma: no cover
    telebot = None  # type: ignore
from dotenv import load_dotenv
from openai import OpenAI

from pine import PineconeClient, create_embedding

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
MEMORY_INDEX_NAME = os.getenv("PINECONE_MEMORIES_INDEX_NAME", "assistant-memories")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-5")
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "10"))

if not TELEGRAM_BOT_TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN не задан в .env")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY не задан в .env")
if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY не задан в .env")
if telebot is None:
    raise RuntimeError(
        "pytelegrambotapi не установлен. Установите пакет `pytelegrambotapi` в виртуальном окружении."
    )

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def safe_reply(message: Any, text: str) -> None:
    try:
        bot.reply_to(message, text)
    except Exception as exc:
        result = getattr(exc, 'result', None)
        if isinstance(result, dict):
            error_code = result.get('error_code')
        else:
            error_code = None

        if error_code == 403 or 'Forbidden' in str(exc):
            logger.warning('Telegram reply blocked by user: %s', exc)
            return

        logger.error('Failed to send Telegram reply: %s', exc, exc_info=True)
        raise


@dataclass
class MemoryEntry:
    id: str
    text: str
    score: float
    metadata: dict[str, Any]


def _get_openai_client() -> OpenAI:
    http_client = httpx.Client(trust_env=False)
    return OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, http_client=http_client)


def _get_memory_client() -> PineconeClient:
    client = PineconeClient(api_key=PINECONE_API_KEY, index_name=MEMORY_INDEX_NAME)
    client.create_index(dimension=1536, metric="cosine")
    return client


def save_memory(text: str, user_id: int, username: str | None) -> str:
    memory_client = _get_memory_client()
    logger.info('Сохраняем память для user_id=%s username=%s', user_id, username)
    vector = create_embedding(text)
    memory_id = str(uuid4())
    metadata = {
        "text": text,
        "user_id": user_id,
        "username": username,
    }
    memory_client.write([
        {
            "id": memory_id,
            "values": vector,
            "metadata": metadata,
        }
    ])
    return memory_id


def get_memory_context(query: str, top_k: int = MEMORY_TOP_K) -> List[MemoryEntry]:
    memory_client = _get_memory_client()
    query_vector = create_embedding(query)
    matches = memory_client.search_vectors(query_vector=query_vector, top_k=top_k)
    result: List[MemoryEntry] = []
    logger.info('Поиск памяти для запроса=%r top_k=%d, найдено=%d', query, top_k, len(matches))
    for match in matches:
        metadata = match.get("metadata") or {}
        result.append(MemoryEntry(
            id=match.get("id", ""),
            text=metadata.get("text", ""),
            score=float(match.get("score", 0.0)),
            metadata=metadata,
        ))
    return result


def build_memory_prompt(memories: List[MemoryEntry]) -> str:
    if not memories:
        return "У меня пока нет подходящих воспоминаний."
    lines = ["Релевантные воспоминания:"]
    for index, memory in enumerate(memories, start=1):
        lines.append(f"{index}. {memory.text}")
    return "\n".join(lines)


def _extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text and str(output_text).strip():
        return str(output_text)

    output_items = getattr(response, "output", None)
    if not output_items:
        return ""

    for item in output_items:
        content = None
        if isinstance(item, dict):
            content = item.get("content")
        else:
            content = getattr(item, "content", None)

        if not content:
            continue

        for element in content:
            if isinstance(element, dict):
                text = element.get("text")
            else:
                text = getattr(element, "text", None)
            if text and str(text).strip():
                return str(text)

    return ""


def _extract_chat_message(response: Any) -> str:
    choices = getattr(response, "choices", [])
    if not choices:
        return ""

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    if message is None:
        if isinstance(first_choice, dict):
            message = first_choice.get("message")
        if message is None:
            return str(first_choice)

    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)

    if content and str(content).strip():
        return str(content)
    return ""


def generate_response(user_text: str, memories: List[MemoryEntry]) -> str:
    client = _get_openai_client()
    memory_prompt = build_memory_prompt(memories)
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — умный телеграм-бот-помощник. "
                "Перед каждым ответом используй релевантные воспоминания из базы памяти. "
                "Если нет подходящих воспоминаний, просто отвечай по запросу пользователя."
            ),
        },
        {
            "role": "system",
            "content": memory_prompt,
        },
        {
            "role": "user",
            "content": user_text,
        },
    ]

    instruction_text = (
        "Ты — умный телеграм-бот-помощник. "
        "Перед каждым ответом используй релевантные воспоминания из базы памяти. "
        "Если нет подходящих воспоминаний, просто отвечай по запросу пользователя."
    )
    prompt_text = f"{memory_prompt}\n\nВопрос: {user_text}"
    logger.info('Генерируем ответ для user_text=%r с %d релевантными воспоминаниями', user_text, len(memories))
    logger.debug('Prompt for OpenAI: %s', prompt_text)

    if hasattr(client, "responses"):
        logger.info('Используем OpenAI Responses API для генерации ответа')
        response = client.responses.create(
            model=CHAT_MODEL,
            instructions=instruction_text,
            input=prompt_text,
            max_output_tokens=800,
        )
        result = _extract_response_text(response)
        if result:
            return result

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=cast(Any, messages),
        max_completion_tokens=800,
    )

    result = _extract_chat_message(response)
    if result:
        logger.info('Ответ получен через chat.completions, длина=%d', len(result))
        return result

    # fallback: try a shorter friendly answer using the responses API or static text
    if hasattr(client, "responses"):
        logger.warning('Основной ответ пустой, пробуем fallback через Responses API')
        fallback_prompt = f"Ответь коротко на вопрос: {user_text}"
        response = client.responses.create(
            model=CHAT_MODEL,
            instructions=instruction_text,
            input=fallback_prompt,
            max_output_tokens=200,
        )
        result = _extract_response_text(response)
        if result:
            logger.info('Fallback ответ получен, длина=%d', len(result))
            return result

    logger.error('Не удалось сформировать ответ для user_text=%r', user_text)
    return "Извините, я не смог сформировать ответ. Попробуйте переформулировать вопрос."


@bot.message_handler(commands=["start", "help"])
def handle_start(message: Any) -> None:
    safe_reply(
        message,
        (
            "Привет! Я бот-помощник, который запоминает полезные данные и использует их в ответах.\n"
            "Используй /save <текст> чтобы сохранить информацию.\n"
            "Я также могу отвечать на любые вопросы, учитывая сохранённые воспоминания."
        ),
    )


@bot.message_handler(commands=["save"])
def handle_save(message: Any) -> None:
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2 or not parts[1].strip():
        safe_reply(message, "Пожалуйста, укажи текст для сохранения: /save <текст>")
        return

    text = parts[1].strip()
    memory_id = save_memory(text, message.from_user.id, message.from_user.username)
    safe_reply(message, f"Сохранено как память с id={memory_id}.")


@bot.message_handler(commands=["memories", "context"])
def handle_list_memories(message: Any) -> None:
    memories = get_memory_context(message.text, top_k=MEMORY_TOP_K)
    if not memories:
        safe_reply(message, "В базе пока нет подходящих воспоминаний.")
        return

    lines = [f"{idx}. {entry.text} (score={entry.score:.4f})" for idx, entry in enumerate(memories, start=1)]
    safe_reply(message, "Релевантные воспоминания:\n" + "\n".join(lines))


@bot.message_handler(func=lambda message: True)
def handle_chat(message: Any) -> None:
    user_text = message.text.strip()
    if not user_text:
        return

    logger.info('Получено сообщение от пользователя id=%s username=%s', getattr(message.from_user, 'id', None), getattr(message.from_user, 'username', None))
    memories = get_memory_context(user_text, top_k=MEMORY_TOP_K)
    answer = generate_response(user_text, memories)
    if not answer or not str(answer).strip():
        logger.warning("OpenAI returned empty answer for user_text=%s", user_text)
        answer = "Извините, я не смог сформировать ответ. Повторите запрос позже."

    safe_reply(message, answer)


if __name__ == "__main__":
    logger.info("Запуск телеграм-бота")
    bot.infinity_polling(timeout=60, long_polling_timeout=60)
