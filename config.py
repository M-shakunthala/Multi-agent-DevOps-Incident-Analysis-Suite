import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
DOTENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=DOTENV_PATH)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

MODEL = "openai/gpt-4o-mini"
MAX_REVISIONS = 3
SEO_THRESHOLD = 0.75
AEO_THRESHOLD = 0.75


def _show_message(message: str, level: str = "info") -> None:
    try:
        import streamlit as st

        if level == "error":
            st.error(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.info(message)
    except ImportError:
        if level == "error":
            logging.error(message)
        elif level == "warning":
            logging.warning(message)
        else:
            logging.info(message)


def init_client() -> OpenAI | None:
    """Initialize the OpenRouter client from environment variables."""
    client = None

    if not OPENROUTER_API_KEY:
        _show_message(
            "OPENROUTER_API_KEY is not configured. Please add it to .env and restart the app.",
            level="error",
        )
    else:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
        )
        _show_message("OpenRouter client initialized.", level="info")

    return client
