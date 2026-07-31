from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END

from RAG import RAGEngine
from preprocessing import LogPreprocessor
from notification_agent import TelegramNotificationAgent

logging.basicConfig(level=logging.INFO)

SIMILARITY_THRESHOLD = 0.35


# ── Shared State ────────────────────────────────────────────────────────────

class IncidentState(TypedDict, total=False):
    # inputs
    upload_dir: str
    store_dir: str
    # reader
    raw_files: List[str]
    log_text: str
    chunk_count: int
    # classifier
    severity: str
    priority: str
    # rag
    indexed_chunks: int
    top_score: float
    top_chunk_text: str
    rag_match: bool
    # jira
    jira_ticket: Dict[str, Any]
    # notification
    notification_sent: bool
    notification_error: Optional[str]
    # final
    result: Dict[str, Any]


# ── Node Functions ───────────────────────────────────────────────────────────

def log_reader_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] log_reader_node")
    upload_dir = state.get("upload_dir", "user_uploads")
    preprocessor = LogPreprocessor(upload_dir=upload_dir)
    files = preprocessor.list_upload_files()
    chunks = preprocessor.preprocess_all()
    state["raw_files"] = [f.name for f in files]
    state["log_text"] = "\n\n".join(c.text for c in chunks)
    state["chunk_count"] = len(chunks)
    return state


def severity_classifier_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] severity_classifier_node")
    text = state.get("log_text", "").upper()
    if any(k in text for k in ["CRITICAL", "FATAL", "PANIC", "DOWN", "OUTAGE"]):
        severity = "critical"
        priority = "Critical"
    elif any(k in text for k in ["ERROR", "EXCEPTION", "FAILED", "HTTP 500", "TIMEOUT"]):
        severity = "critical"
        priority = "High"
    elif any(k in text for k in ["WARN", "WARNING", "SLOW", "RETRY", "THRESHOLD"]):
        severity = "warning"
        priority = "Medium"
    else:
        severity = "info"
        priority = "Low"
    state["severity"] = severity
    state["priority"] = priority
    return state


def rag_retriever_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] rag_retriever_node")
    upload_dir = state.get("upload_dir", "user_uploads")
    store_dir = state.get("store_dir", "rag_store")
    engine = RAGEngine(upload_dir=upload_dir, store_dir=store_dir)
    indexed = engine.ingest()
    state["indexed_chunks"] = indexed

    if indexed == 0:
        state["rag_match"] = False
        state["top_score"] = 0.0
        state["top_chunk_text"] = ""
        return state

    log_text = state.get("log_text", "")
    lines = [l.strip() for l in log_text.splitlines() if l.strip()]
    key_lines = [l[:120] for l in lines if any(k in l.upper() for k in ["ERROR", "WARN", "CRITICAL", "FAILED", "EXCEPTION"])]
    query = " ".join(key_lines)[:500] or " ".join(lines[:10])[:500] or "incident analysis"

    results = engine.retrieve(query, top_k=3)
    top_chunk, top_score = results[0]
    state["top_score"] = top_score
    state["top_chunk_text"] = top_chunk.text
    state["rag_match"] = top_score >= SIMILARITY_THRESHOLD
    return state


def solution_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] solution_node — existing issue found in RAG")
    state["result"] = {
        "existing_issue": True,
        "solution": (
            f"Similar incident found in RAG with score {state['top_score']:.2f}.\n"
            f"Returned solution/context from the vector store:\n\n{state['top_chunk_text']}"
        ),
        "top_score": state["top_score"],
        "chunk_count": state.get("chunk_count", 0),
        "indexed_chunks": state.get("indexed_chunks", 0),
    }
    return state


def jira_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] jira_node — creating ticket")
    log_text = state.get("log_text", "")
    lines = [l.strip() for l in log_text.splitlines() if l.strip()]
    key_lines = [l[:120] for l in lines if any(k in l.upper() for k in ["ERROR", "WARN", "CRITICAL", "FAILED", "EXCEPTION"])]
    summary = " ".join(key_lines)[:300] or "Incident detected"

    ticket = {
        "ticket_id": f"INC-{random.randint(1000, 9999)}",
        "summary": summary,
        "priority": state.get("priority", "High"),
        "description": "Generated from unmatched incident logs.",
        "status": "created",
    }
    state["jira_ticket"] = ticket
    return state


def notification_node(state: IncidentState) -> IncidentState:
    logging.info("[Node] notification_node — sending Telegram alert")
    upload_dir = state.get("upload_dir", "user_uploads")
    store_dir = state.get("store_dir", "rag_store")
    jira = state.get("jira_ticket", {})
    log_text = state.get("log_text", "")

    # extract service name
    service = "unknown-service"
    for key in ["service=", "service:", "app=", "app:"]:
        if key in log_text.lower():
            part = log_text.lower().split(key, 1)[1].split()[0].strip(" ,;:\n")
            service = part
            break

    notifier = TelegramNotificationAgent()
    result = notifier.notify(
        severity="critical",
        service=service,
        issue=jira.get("summary", "Unknown incident"),
        recommended_fix="A JIRA ticket has been created for this new incident.",
        jira_ticket=jira.get("ticket_id"),
        checklist=[
            "Review the new incident and attach log context.",
            "Assign an engineer to investigate.",
            "Monitor the service for recurrence.",
        ],
    )

    # save to rag history
    engine = RAGEngine(upload_dir=upload_dir, store_dir=store_dir)
    preprocessor = LogPreprocessor(upload_dir=upload_dir)
    for path in Path(upload_dir).iterdir():
        if path.is_file() and path.suffix.lower() in preprocessor.SUPPORTED_EXTENSIONS:
            engine.add_history_file(path)

    state["notification_sent"] = result.success
    state["notification_error"] = result.error
    state["result"] = {
        "existing_issue": False,
        "message": "No matching incident found in RAG. JIRA ticket created.",
        "jira_ticket": jira,
        "notification": {
            "sent": result.success,
            "error": result.error,
        },
        "chunk_count": state.get("chunk_count", 0),
        "indexed_chunks": state.get("indexed_chunks", 0),
    }
    return state


# ── Conditional Edge ─────────────────────────────────────────────────────────

def route_after_rag(state: IncidentState) -> str:
    if state.get("rag_match"):
        return "solution_node"
    return "jira_node"


# ── Build Graph ──────────────────────────────────────────────────────────────

def build_graph() -> Any:
    graph = StateGraph(IncidentState)

    graph.add_node("log_reader", log_reader_node)
    graph.add_node("severity_classifier", severity_classifier_node)
    graph.add_node("rag_retriever", rag_retriever_node)
    graph.add_node("solution_node", solution_node)
    graph.add_node("jira_node", jira_node)
    graph.add_node("notification_node", notification_node)

    graph.set_entry_point("log_reader")
    graph.add_edge("log_reader", "rag_retriever")

    # conditional edge — if RAG match → solution, else → jira
    graph.add_conditional_edges(
        "rag_retriever",
        route_after_rag,
        {
            "solution_node": "solution_node",
            "jira_node": "jira_node",
        },
    )

    graph.add_edge("solution_node", END)
    graph.add_edge("jira_node", "severity_classifier")
    graph.add_edge("severity_classifier", "notification_node")
    graph.add_edge("notification_node", END)

    return graph.compile()


def run_graph(upload_dir: str = "user_uploads", store_dir: str = "rag_store") -> Dict[str, Any]:
    app = build_graph()
    final_state = app.invoke({
        "upload_dir": upload_dir,
        "store_dir": store_dir,
    })
    return final_state.get("result", {})


if __name__ == "__main__":
    result = run_graph()
    print("Result:", result)
