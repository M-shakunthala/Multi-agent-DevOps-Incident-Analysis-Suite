from pathlib import Path
from typing import Any, List

import streamlit as st

import config as app_config
from langraph_engine import run_graph
from preprocessing import LogPreprocessor


class IncidentRAGUI:
    """Streamlit UI for uploading logs, checking RAG, and raising incidents."""

    def __init__(
        self,
        upload_dir: str = "user_uploads",
        store_dir: str = "rag_store",
        similarity_threshold: float = 0.35,
    ):
        self.upload_dir = Path(upload_dir)
        self.store_dir = Path(store_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        # Clear stale uploads on startup
        for f in self.upload_dir.iterdir():
            if f.is_file():
                f.unlink()
        self.preprocessor = LogPreprocessor(upload_dir=self.upload_dir)
        self.similarity_threshold = similarity_threshold

    def save_uploaded_files(self, uploaded_files: List[Any]) -> List[str]:
        # Clear old uploads before saving new ones
        for old_file in self.upload_dir.iterdir():
            if old_file.is_file():
                old_file.unlink()
        saved_names = []
        for upload in uploaded_files:
            destination = self.upload_dir / upload.name
            destination.write_bytes(upload.read())
            saved_names.append(upload.name)
        return saved_names

    def analyze_uploads(self) -> dict:
        files = self.preprocessor.list_upload_files()
        if not files:
            return {"success": False, "error": "No uploaded files found."}
        result = run_graph(
            upload_dir=str(self.upload_dir),
            store_dir=str(self.store_dir),
        )
        return {"success": True, **result}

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
                if result.get("debug_scores"):
                    st.write("All scores:", result["debug_scores"])
            else:
                jira = result.get("jira_ticket", {})
                priority = jira.get("priority", "Unknown")
                priority_color = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(priority, "⚪")
                st.error(f"New incident detected — Priority: {priority_color} {priority}")
                st.warning(result.get("message"))
                st.subheader("Created JIRA ticket")
                st.json(jira)
                notification = result.get("notification", {})
                if notification.get("sent"):
                    st.success("Telegram notification was sent.")
                else:
                    st.error(f"Telegram notification failed: {notification.get('error')}")

            st.write("Indexed chunks:", result.get("indexed_chunks"))
            st.write("Processed chunks:", result.get("chunk_count"))


if __name__ == "__main__":
    IncidentRAGUI().run()
