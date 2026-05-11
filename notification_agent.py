import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

TELEGRAM_API_URL = "https://api.telegram.org"


@dataclass
class TelegramNotificationResult:
    success: bool
    message: str
    error: Optional[str] = None
    response: Optional[Dict[str, Any]] = None


class TelegramNotificationAgent:
    """Sends Telegram notifications for severity incidents or created JIRA tickets."""

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        self.bot_token = bot_token or TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID

    def _escape_markdown_v2(self, text: str) -> str:
        """Escape special characters for Telegram MarkdownV2."""
        escape_chars = r"_*[]()~`>#+-=|{}.!"
        return "".join(f"\\{char}" if char in escape_chars else char for char in text)

    def _build_message(
        self,
        severity: str,
        service: str,
        issue: str,
        recommended_fix: str,
        jira_ticket: Optional[str],
        checklist: List[str],
    ) -> str:
        lines = [
            "🚨 Critical Incident Detected" if severity == "critical" else "⚠️ Incident Notification",
            "",
            f"Service:\n{self._escape_markdown_v2(service)}",
            "",
            f"Issue:\n{self._escape_markdown_v2(issue)}",
            "",
            f"Recommended Fix:\n{self._escape_markdown_v2(recommended_fix)}",
        ]

        if jira_ticket:
            lines.extend(["", f"JIRA:\n{self._escape_markdown_v2(jira_ticket)}"])

        if checklist:
            lines.append("")
            lines.append("Checklist:")
            for item in checklist:
                lines.append(f"\\- {self._escape_markdown_v2(item)}")

        return "\n".join(lines)

    def _send_telegram_message(self, text: str) -> TelegramNotificationResult:
        if not self.bot_token or not self.chat_id:
            return TelegramNotificationResult(
                success=False,
                message=text,
                error="Telegram bot token or chat ID is not configured.",
            )

        url = f"{TELEGRAM_API_URL}/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "MarkdownV2",
        }

        response = requests.post(url, json=payload, timeout=10)
        if response.ok:
            return TelegramNotificationResult(
                success=True,
                message=text,
                response=response.json(),
            )

        return TelegramNotificationResult(
            success=False,
            message=text,
            error=f"Telegram API returned {response.status_code}: {response.text}",
            response=response.json() if response.headers.get("content-type", "").startswith("application/json") else None,
        )

    def should_notify(self, severity: str, jira_ticket: Optional[str]) -> bool:
        return severity == "critical" or bool(jira_ticket)

    def notify(
        self,
        severity: str,
        service: str,
        issue: str,
        recommended_fix: str,
        jira_ticket: Optional[str] = None,
        checklist: Optional[List[str]] = None,
    ) -> TelegramNotificationResult:
        checklist = checklist or []
        if not self.should_notify(severity, jira_ticket):
            return TelegramNotificationResult(
                success=False,
                message="Notification not sent because severity is not critical and no JIRA ticket was created.",
            )

        text = self._build_message(
            severity=severity,
            service=service,
            issue=issue,
            recommended_fix=recommended_fix,
            jira_ticket=jira_ticket,
            checklist=checklist,
        )
        return self._send_telegram_message(text)


def example_usage() -> None:
    agent = TelegramNotificationAgent()
    result = agent.notify(
        severity="critical",
        service="payment-service",
        issue="Redis memory exhaustion causing pod crashes",
        recommended_fix="Scale Redis memory limits",
        jira_ticket="INC-1023",
        checklist=[
            "Restart Redis",
            "Verify latency",
            "Monitor for 30 mins",
        ],
    )

    print("Success:", result.success)
    print("Error:", result.error)
    print("Message:\n", result.message)


if __name__ == "__main__":
    example_usage()
