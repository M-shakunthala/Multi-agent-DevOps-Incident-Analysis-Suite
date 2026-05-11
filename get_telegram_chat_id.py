#!/usr/bin/env python3
"""
Helper script to get Telegram chat ID for bot notifications.
Run this after setting TELEGRAM_BOT_TOKEN in .env
"""

import os
import requests
from dotenv import load_dotenv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_API_URL = "https://api.telegram.org"

def get_chat_id():
    if not TELEGRAM_BOT_TOKEN:
        print("Error: TELEGRAM_BOT_TOKEN not found in .env")
        return

    url = f"{TELEGRAM_API_URL}/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    response = requests.get(url, timeout=10)

    if response.ok:
        data = response.json()
        if data.get("result"):
            print("Recent updates:")
            for update in data["result"]:
                if "message" in update:
                    chat = update["message"]["chat"]
                    print(f"Chat ID: {chat['id']}, Type: {chat['type']}, Title: {chat.get('title', chat.get('username', 'N/A'))}")
        else:
            print("No recent updates found. Send a message to your bot first.")
    else:
        print(f"Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    print("Getting Telegram chat ID...")
    print("Make sure you've sent a message to your bot recently.")
    get_chat_id()