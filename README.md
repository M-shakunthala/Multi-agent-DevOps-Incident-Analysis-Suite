# Multi-agent DevOps Incident Analysis Suite

## Overview

This project provides an end-to-end incident log ingestion and analysis workflow using:

- log upload UI (`ui.py` via Streamlit)
- preprocessing and chunking
- embedding-based RAG retrieval (`RAG.py`)
- multi-agent orchestration (`langraph_engine.py`)
- Telegram notification on new critical issues (`notification_agent.py`)

## Files

- `config.py` — loads `.env` and initializes OpenRouter client
- `preprocessing.py` — log normalization, timestamp cleanup, chunking, metadata extraction
- `RAG.py` — in-memory RAG embedding and similarity search
- `langraph_engine.py` — orchestrator with agent routing and error handling
- `notification_agent.py` — sends Telegram alerts for JIRA-worthy incidents
- `ui.py` — Streamlit app for file uploads and RAG checking
- `main.py` — workflow entrypoint with graph state and node definitions
- `.env.example` — example environment file
- `requirements.txt` — Python dependencies

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Copy `.env.example` to `.env` and add your credentials:

```bash
cp .env.example .env
```

3. Set values in `.env`:

- `OPENROUTER_API_KEY`: Get from https://openrouter.ai/keys
- `TELEGRAM_BOT_TOKEN`: Create a bot with @BotFather on Telegram, get the token
- `TELEGRAM_CHAT_ID`:
  - Send a message to your bot
  - Visit `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`
  - Find the "chat" object and use the "id" field (should be a negative number for groups, positive for private chats)

## Getting Telegram Chat ID

1. Create a bot with @BotFather on Telegram
2. Get the bot token
3. Send a message to your bot or add it to a group
4. Visit: `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates`
5. Look for the "chat" object in the response
6. Use the "id" field as `TELEGRAM_CHAT_ID`

Example response:

```json
{
  "result": [
    {
      "message": {
        "chat": {
          "id": 123456789,
          "type": "private"
        }
      }
    }
  ]
}
```

## Running the UI

```bash
streamlit run ui.py
```

## Notes

- Uploads are stored in `user_uploads/`
- Historical RAG content is stored in `rag_store/`
- Supported file extensions: `.txt`, `.json`, `.jsonl`, `.log`, `.syslog`
- Incoming logs are chunked, embedded, and checked against the historical RAG store
- If no matching incident exists, the system simulates JIRA ticket creation, saves the logs to history, and sends a Telegram notification

## Missing or optional improvements

- actual persistent vector DB backend (Pinecone / Chroma / Qdrant)
- real JIRA integration
- production-grade alert routing and authorization
