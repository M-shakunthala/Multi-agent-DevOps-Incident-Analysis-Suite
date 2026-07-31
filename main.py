from __future__ import annotations

from langraph_engine import build_graph, run_graph


def main() -> None:
    print("=== LangGraph Workflow Nodes & Edges ===")
    app = build_graph()
    print(app.get_graph().draw_ascii())

    print("\n=== Executing LangGraph Workflow ===")
    result = run_graph(upload_dir="user_uploads", store_dir="rag_store")

    print("\n=== Final Result ===")
    if result.get("existing_issue"):
        print("✅ Existing issue found in RAG")
        print(result.get("solution"))
    else:
        print("🚨 New incident — JIRA ticket created")
        print("Ticket:", result.get("jira_ticket"))
        print("Notification sent:", result.get("notification", {}).get("sent"))


if __name__ == "__main__":
    main()
