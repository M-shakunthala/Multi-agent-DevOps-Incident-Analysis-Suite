import random
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st

import config as app_config
from RAG import RAGEngine
from notification_agent import TelegramNotificationAgent
from preprocessing import LogPreprocessor


class IncidentRAGUI:
    """Streamlit UI for uploading logs, checking RAG, and raising incidents."""

    def __init__(
        self,
        upload_dir: str = "user_uploads",
        store_dir: str = "rag_store",
        similarity_threshold: float = 0.75,
    ):
        self.upload_dir = Path(upload_dir)
        self.store_dir = Path(store_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessor = LogPreprocessor(upload_dir=self.upload_dir)
        self.rag_engine = RAGEngine(upload_dir=self.upload_dir, store_dir=self.store_dir)
        self.notifier = TelegramNotificationAgent()
        self.similarity_threshold = similarity_threshold

    def save_uploaded_files(self, uploaded_files: List[Any]) -> List[str]:
        saved_names = []
        for upload in uploaded_files:
            destination = self.upload_dir / upload.name
            destination.write_bytes(upload.read())
            saved_names.append(upload.name)
        return saved_names

    def _build_query_from_logs(self, text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        # Extract key error/warning lines for summary
        key_lines = []
        for line in lines[:20]:  # Check first 20 lines
            if any(keyword in line.upper() for keyword in ['ERROR', 'WARN', 'CRITICAL', 'FAILED', 'EXCEPTION']):
                key_lines.append(line[:100])  # Limit line length
        if key_lines:
            return " ".join(key_lines)[:200]  # Limit total summary length
        return " ".join(lines[:5])[:200] or "incident analysis"

    def _simulate_jira_ticket(self, summary: str) -> dict:
        ticket_id = f"INC-{random.randint(1000, 9999)}"
        return {
            "ticket_id": ticket_id,
            "summary": summary,
            "description": "Generated from unmatched incident logs.",
            "status": "created",
        }

    def _extract_service_from_logs(self, text: str) -> str:
        candidates = ["service=", "service:", "app=", "app:", "application=", "application:"]
        lower_text = text.lower()
        for key in candidates:
            if key in lower_text:
                part = lower_text.split(key, 1)[1].split()[0].strip(" ,;:\n")
                return part
        return "unknown-service"

    def _format_solution(self, retrieved_context: str, similarity: float) -> str:
        return (
            f"Similar incident found in RAG with score {similarity:.2f}.\n"
            "Returned solution/context from the vector store:\n\n"
            f"{retrieved_context}"
        )

    def analyze_uploads(self) -> dict:
        files = self.preprocessor.list_upload_files()
        if not files:
            return {"success": False, "error": "No uploaded files found."}

        chunks = self.preprocessor.preprocess_all()
        chunk_count = len(chunks)
        raw_text = "\n\n".join(chunk.text for chunk in chunks)
        query = self._build_query_from_logs(raw_text)
        service_name = self._extract_service_from_logs(raw_text)

        try:
            indexed = self.rag_engine.ingest()
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}

        if indexed == 0:
            summary = self._build_query_from_logs(raw_text)
            jira_ticket = self._simulate_jira_ticket(summary)
            notification = self.notifier.notify(
                severity="critical",
                service=service_name,
                issue=summary,
                recommended_fix="A JIRA ticket has been created for this new incident.",
                jira_ticket=jira_ticket["ticket_id"],
                checklist=[
                    "Review the new incident and attach log context.",
                    "Assign an engineer to investigate.",
                    "Monitor the service for recurrence.",
                ],
            )
            for path in self.upload_dir.iterdir():
                if path.is_file() and path.suffix.lower() in self.preprocessor.SUPPORTED_EXTENSIONS:
                    self.rag_engine.add_history_file(path)
            return {
                "success": True,
                "existing_issue": False,
                "reason": "critical",
                "message": "No RAG history exists yet. New incident ticket created.",
                "jira_ticket": jira_ticket,
                "notification": {
                    "sent": notification.success,
                    "error": notification.error,
                    "message": notification.message,
                },
                "chunk_count": chunk_count,
                "indexed_chunks": indexed,
            }

        try:
            retrieved = self.rag_engine.retrieve(query, top_k=3)
        except RuntimeError as exc:
            return {"success": False, "error": str(exc)}

        if not retrieved:
            summary = self._build_query_from_logs(raw_text)
            jira_ticket = self._simulate_jira_ticket(summary)
            notification = self.notifier.notify(
                severity="critical",
                service=service_name,
                issue=summary,
                recommended_fix="A JIRA ticket has been created for this new incident.",
                jira_ticket=jira_ticket["ticket_id"],
                checklist=[
                    "Review the new incident and attach log context.",
                    "Assign an engineer to investigate.",
                    "Monitor the service for recurrence.",
                ],
            )
            for path in self.upload_dir.iterdir():
                if path.is_file() and path.suffix.lower() in self.preprocessor.SUPPORTED_EXTENSIONS:
                    self.rag_engine.add_history_file(path)
            return {
                "success": True,
                "existing_issue": False,
                "reason": "critical",
                "message": "No matching incident found in RAG. JIRA ticket created.",
                "jira_ticket": jira_ticket,
                "notification": {
                    "sent": notification.success,
                    "error": notification.error,
                    "message": notification.message,
                },
                "chunk_count": chunk_count,
                "indexed_chunks": indexed,
            }

        top_chunk, top_score = retrieved[0]
        is_existing = top_score >= self.similarity_threshold

        if is_existing:
            solution = self._format_solution(top_chunk.text, top_score)
            return {
                "success": True,
                "existing_issue": True,
                "solution": solution,
                "top_score": top_score,
                "chunk_count": chunk_count,
                "indexed_chunks": indexed,
            }

        summary = self._build_query_from_logs(raw_text)
        jira_ticket = self._simulate_jira_ticket(summary)
        notification = self.notifier.notify(
            severity="critical",
            service=service_name,
            issue=summary,
            recommended_fix="A JIRA ticket has been created for this new incident.",
            jira_ticket=jira_ticket["ticket_id"],
            checklist=[
                "Review the new incident and attach log context.",
                "Assign an engineer to investigate.",
                "Monitor the service for recurrence.",
            ],
        )
        for path in self.upload_dir.iterdir():
            if path.is_file() and path.suffix.lower() in self.preprocessor.SUPPORTED_EXTENSIONS:
                self.rag_engine.add_history_file(path)

        return {
            "success": True,
            "existing_issue": False,
            "reason": "critical",
            "message": "No matching incident found in RAG. JIRA ticket created.",
            "jira_ticket": jira_ticket,
            "notification": {
                "sent": notification.success,
                "error": notification.error,
                "message": notification.message,
            },
            "chunk_count": chunk_count,
            "indexed_chunks": indexed,
        }

    def run(self) -> None:
        st.set_page_config(page_title="Incident RAG Uploader", layout="wide")
        st.title("Incident RAG Upload and Detection")

        st.markdown(
            "Upload logs or incident files from your system. The app will chunk and embed the logs, "
            "check against the RAG store, and either return an existing solution or raise a JIRA ticket."
        )

        if not app_config.OPENROUTER_API_KEY:
            st.error("OPENROUTER_API_KEY is not configured. Please add it to .env and restart the app.")

        if not app_config.TELEGRAM_BOT_TOKEN or not app_config.TELEGRAM_CHAT_ID:
            st.warning("Telegram credentials are not configured. Notifications will fail. Please add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to .env")

        uploaded_files = st.file_uploader(
            "Upload incident files",
            type=["txt", "json", "jsonl", "log", "syslog"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            saved_names = self.save_uploaded_files(uploaded_files)
            st.success(f"Saved {len(saved_names)} files to {self.upload_dir}")
            st.write("Uploaded files:", saved_names)

        if st.button("Analyze uploaded logs"):
            with st.spinner("Analyzing logs and checking RAG..."):
                result = self.analyze_uploads()

            if not result.get("success"):
                st.error(result.get("error"))
                return

            if result.get("existing_issue"):
                st.success("Existing issue found in RAG.")
                st.code(result.get("solution"), language="text")
                st.write(f"Top similarity score: {result.get('top_score'):.2f}")
            else:
                st.error("Reason: critical")
                st.warning(result.get("message"))
                st.subheader("Created JIRA ticket")
                st.json(result.get("jira_ticket"))
                notification = result.get("notification", {})
                if notification.get("sent"):
                    st.success("Telegram notification was sent.")
                else:
                    st.error(f"Telegram notification failed: {notification.get('error')}")

            st.write("Indexed chunks:", result.get("indexed_chunks"))
            st.write("Processed chunks:", result.get("chunk_count"))


if __name__ == "__main__":
    IncidentRAGUI().run()
