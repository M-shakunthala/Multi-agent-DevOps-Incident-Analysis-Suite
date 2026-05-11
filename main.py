
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langraph_engine import MasterOrchestrator


@dataclass
class AgentState:
    name: str
    status: str = "pending"
    output: Optional[Dict[str, Any]] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class GraphNode:
    id: str
    label: str
    description: str
    tool: Optional[str] = None


@dataclass
class GraphEdge:
    source: str
    target: str
    label: Optional[str] = None


class LangGraphWorkflow:
    def __init__(self):
        self.agent_states: Dict[str, AgentState] = {}
        self.nodes: List[GraphNode] = []
        self.edges: List[GraphEdge] = []
        self._build_graph()

    def _add_node(self, node_id: str, label: str, description: str, tool: Optional[str] = None) -> None:
        self.nodes.append(GraphNode(id=node_id, label=label, description=description, tool=tool))
        self.agent_states[node_id] = AgentState(name=node_id)

    def _add_edge(self, source: str, target: str, label: Optional[str] = None) -> None:
        self.edges.append(GraphEdge(source=source, target=target, label=label))

    def _build_graph(self) -> None:
        self._add_node(
            "user_uploads",
            "USER UPLOADS",
            "Logs / incident files (txt, json, syslog, kubectl logs, cloudwatch logs)",
        )
        self._add_node(
            "api_gateway",
            "API GATEWAY",
            "FastAPI / Streamlit backend that accepts uploads and triggers processing.",
        )
        self._add_node(
            "preprocessing",
            "PREPROCESSING LAYER",
            "Chunk logs, clean timestamps, normalize formats, extract metadata.",
        )
        self._add_node(
            "vector_db",
            "VECTOR DB (RAG)",
            "Embeddings store for historical incidents, runbooks, KB docs, and root-cause history.",
        )
        self._add_node(
            "langgraph_engine",
            "LANGGRAPH ENGINE",
            "Multi-agent orchestration brain for routing and decision-making.",
        )
        self._add_node(
            "log_reader_agent",
            "Log Reader Agent",
            "Reads user uploads and produces cleaned log chunks.",
        )
        self._add_node(
            "rag_retriever_agent",
            "RAG Retriever Agent",
            "Performs vector search and retrieves similar incident context.",
        )
        self._add_node(
            "remediation_agent",
            "Remediation Agent",
            "Generates remediation steps for warning-level incidents.",
        )
        self._add_node(
            "cookbook_agent",
            "Cookbook Agent",
            "Provides runbook guidance for informational incidents.",
        )
        self._add_node(
            "jira_agent",
            "JIRA Agent",
            "Creates an incident ticket for critical severity findings.",
        )
        self._add_node(
            "notification_agent",
            "Notification Agent",
            "Sends alerts and summaries via Slack/Email/PagerDuty/Telegram.",
        )
        self._add_node(
            "final_report",
            "FINAL INCIDENT REPORT",
            "Summarizes RCA, severity, fixes, checklist, and created tickets.",
        )

        self._add_edge("user_uploads", "api_gateway")
        self._add_edge("api_gateway", "preprocessing")
        self._add_edge("preprocessing", "vector_db")
        self._add_edge("vector_db", "langgraph_engine")
        self._add_edge("langgraph_engine", "log_reader_agent")
        self._add_edge("langgraph_engine", "rag_retriever_agent")
        self._add_edge("langgraph_engine", "remediation_agent")
        self._add_edge("langgraph_engine", "cookbook_agent")
        self._add_edge("langgraph_engine", "jira_agent")
        self._add_edge("log_reader_agent", "notification_agent")
        self._add_edge("rag_retriever_agent", "notification_agent")
        self._add_edge("remediation_agent", "notification_agent")
        self._add_edge("cookbook_agent", "notification_agent")
        self._add_edge("jira_agent", "notification_agent")
        self._add_edge("notification_agent", "final_report")

    def render_graph(self) -> str:
        lines = ["Workflow Nodes:"]
        for node in self.nodes:
            lines.append(f"- {node.id}: {node.label} ({node.description})")
        lines.append("\nWorkflow Edges:")
        for edge in self.edges:
            label = f" [{edge.label}]" if edge.label else ""
            lines.append(f"- {edge.source} -> {edge.target}{label}")
        return "\n".join(lines)

    def update_state(self, node_id: str, status: str, output: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> None:
        if node_id not in self.agent_states:
            return
        self.agent_states[node_id].status = status
        if output is not None:
            self.agent_states[node_id].output = output
        if error is not None:
            self.agent_states[node_id].error = error

    def get_state_snapshot(self) -> Dict[str, Any]:
        return {
            node_id: {
                "status": state.status,
                "output": state.output,
                "error": state.error,
            }
            for node_id, state in self.agent_states.items()
        }

    def execute(self) -> Dict[str, Any]:
        orchestrator = MasterOrchestrator(upload_dir="user_uploads")

        self.update_state("user_uploads", "ready")
        self.update_state("api_gateway", "ready")
        self.update_state("preprocessing", "running")

        # The graph is conceptual but execution is driven by the orchestrator.
        result = orchestrator.run()

        self.update_state("preprocessing", "completed")
        self.update_state("vector_db", "completed")
        self.update_state("langgraph_engine", "completed")

        branch = result["state"].get("decision_branch")
        if branch == "jira":
            self.update_state("jira_agent", "completed", output=result["state"].get("jira_ticket"))
        elif branch == "remediation":
            self.update_state("remediation_agent", "completed", output=result["state"].get("remediation_plan"))
        else:
            self.update_state("cookbook_agent", "completed", output=result["state"].get("cookbook_actions"))

        self.update_state("rag_retriever_agent", "completed", output=result["state"].get("retrieval_context"))
        self.update_state("log_reader_agent", "completed", output={"files": result["state"].get("raw_files", [])})
        self.update_state("notification_agent", "completed", output=result["notification"])
        self.update_state("final_report", "completed", output=result["state"].get("notification"))

        return {
            "graph": {
                "nodes": [node.__dict__ for node in self.nodes],
                "edges": [edge.__dict__ for edge in self.edges],
            },
            "agent_states": self.get_state_snapshot(),
            "result": result,
        }


def main() -> None:
    workflow = LangGraphWorkflow()
    print("=== Workflow Definition ===")
    print(workflow.render_graph())

    print("\n=== Executing LangGraph Workflow ===")
    execution_result = workflow.execute()

    print("\n=== Agent State Snapshot ===")
    for node_id, state in execution_result["agent_states"].items():
        print(f"{node_id}: {state['status']}")
        if state["error"]:
            print(f"  error: {state['error']}")

    print("\n=== Final Incident Report ===")
    final_report = execution_result["result"].get("notification")
    if final_report:
        print(final_report)
    else:
        print("No final incident report generated.")


if __name__ == "__main__":
    main()
