from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from RAG import RAGEngine
from preprocessing import LogChunk, LogPreprocessor


logging.basicConfig(level=logging.INFO)


@dataclass
class AgentResult:
    agent_name: str
    success: bool
    output: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class AgentBase:
    name = "BaseAgent"
    max_retries = 2

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        raise NotImplementedError("Agent must implement execute().")

    def run(self, state: Dict[str, Any]) -> AgentResult:
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                result = self.execute(state)
                if result.success:
                    return result
                last_error = result.error or f"{self.name} failed without error message."
                logging.warning("%s attempt %s failed: %s", self.name, attempt, last_error)
            except Exception as exc:
                last_error = str(exc)
                logging.exception("%s raised exception on attempt %s", self.name, attempt)
        return AgentResult(
            agent_name=self.name,
            success=False,
            error=last_error,
        )


class LogReaderAgent(AgentBase):
    name = "LogReaderAgent"

    def __init__(self, upload_dir: str | Path = "user_uploads"):
        self.preprocessor = LogPreprocessor(upload_dir=upload_dir)

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        files = self.preprocessor.list_upload_files()
        chunks = self.preprocessor.preprocess_all()
        state["raw_files"] = [str(path.name) for path in files]
        state["log_chunks"] = chunks
        state["log_text"] = "\n\n".join(chunk.text for chunk in chunks)
        return AgentResult(
            agent_name=self.name,
            success=True,
            output={
                "file_count": len(files),
                "chunk_count": len(chunks),
            },
        )


class SeverityClassifierAgent(AgentBase):
    name = "SeverityClassifierAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        text = state.get("log_text", "")
        if not text:
            return AgentResult(agent_name=self.name, success=False, error="No log text available.")

        lowered = text.lower()
        if "critical" in lowered or "panic" in lowered or "fatal" in lowered or "error" in lowered:
            severity = "critical"
        elif "warn" in lowered or "warning" in lowered or "deprecated" in lowered:
            severity = "warning"
        else:
            severity = "info"

        state["severity"] = severity
        return AgentResult(
            agent_name=self.name,
            success=True,
            output={"severity": severity},
        )


class RAGRetrieverAgent(AgentBase):
    name = "RAGRetrieverAgent"

    def __init__(self, upload_dir: str | Path = "user_uploads"):
        self.rag_engine = RAGEngine(upload_dir=upload_dir)

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        query = state.get("severity") or "incident analysis"
        if not state.get("log_chunks"):
            return AgentResult(agent_name=self.name, success=False, error="No log chunks available for RAG retrieval.")

        indexed = self.rag_engine.ingest()
        retrieved = self.rag_engine.query(query, top_k=5)
        state["rag_index_size"] = indexed
        state["retrieval_context"] = retrieved["context"]
        state["retrieved_incidents"] = retrieved["retrieved"]

        return AgentResult(
            agent_name=self.name,
            success=True,
            output={
                "indexed_chunks": indexed,
                "retrieved_count": len(retrieved["retrieved"]),
            },
        )


class DecisionNodeAgent(AgentBase):
    name = "DecisionNodeAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        severity = state.get("severity", "info")
        branch = {
            "critical": "jira",
            "warning": "remediation",
            "info": "cookbook",
        }.get(severity, "cookbook")

        state["decision_branch"] = branch
        return AgentResult(
            agent_name=self.name,
            success=True,
            output={"branch": branch},
        )


class JiraAgent(AgentBase):
    name = "JiraAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        summary = f"Incident classified as {state.get('severity')}"
        details = state.get("retrieval_context", "No context available")
        ticket = {
            "key": "RAG-1001",
            "summary": summary,
            "details": details,
        }
        state["jira_ticket"] = ticket
        return AgentResult(agent_name=self.name, success=True, output=ticket)


class RemediationAgent(AgentBase):
    name = "RemediationAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        remediation_steps = [
            "Investigate the error trace in the retrieved context.",
            "Validate the current deployment and configuration.",
            "Apply hotfix or rollback if needed.",
        ]
        state["remediation_plan"] = remediation_steps
        return AgentResult(agent_name=self.name, success=True, output={"steps": remediation_steps})


class CookbookAgent(AgentBase):
    name = "CookbookAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        cookbook_items = [
            "Review the incident summary and compare with previous runs.",
            "Follow the runbook for resilience and diagnostics.",
            "Share findings with the incident response team.",
        ]
        state["cookbook_actions"] = cookbook_items
        return AgentResult(agent_name=self.name, success=True, output={"actions": cookbook_items})


class NotificationAgent(AgentBase):
    name = "NotificationAgent"

    def execute(self, state: Dict[str, Any]) -> AgentResult:
        notification = {
            "severity": state.get("severity"),
            "decision_branch": state.get("decision_branch"),
            "summary": state.get("jira_ticket", {}).get("summary")
            or "No ticket created",
            "metadata": {
                "raw_files": state.get("raw_files", []),
                "retrieved_incidents": state.get("retrieved_incidents", []),
            },
        }
        state["notification"] = notification
        return AgentResult(agent_name=self.name, success=True, output=notification)


class MasterOrchestrator:
    name = "LangGraphMasterOrchestrator"

    def __init__(self, upload_dir: str | Path = "user_uploads"):
        self.upload_dir = upload_dir
        self.state: Dict[str, Any] = {
            "memory": {},
            "history": [],
            "errors": [],
        }
        self.agents = {
            "reader": LogReaderAgent(upload_dir=upload_dir),
            "classifier": SeverityClassifierAgent(),
            "rag": RAGRetrieverAgent(upload_dir=upload_dir),
            "decision": DecisionNodeAgent(),
            "jira": JiraAgent(),
            "remediation": RemediationAgent(),
            "cookbook": CookbookAgent(),
            "notification": NotificationAgent(),
        }

    def execute_agent(self, agent_key: str) -> AgentResult:
        agent = self.agents[agent_key]
        result = agent.run(self.state)
        self.state["history"].append({
            "agent": agent.name,
            "success": result.success,
            "output": result.output,
            "error": result.error,
        })
        if not result.success:
            self.state["errors"].append({"agent": agent.name, "error": result.error})
        return result

    def route_branch(self) -> List[AgentResult]:
        branch = self.state.get("decision_branch")
        if branch == "jira":
            branch_agents = ["jira"]
        elif branch == "remediation":
            branch_agents = ["remediation"]
        else:
            branch_agents = ["cookbook"]

        results = []
        with ThreadPoolExecutor(max_workers=len(branch_agents)) as executor:
            future_map = {
                executor.submit(self.execute_agent, agent_key): agent_key
                for agent_key in branch_agents
            }
            for future in as_completed(future_map):
                results.append(future.result())
        return results

    def recover(self) -> None:
        if self.state["errors"]:
            logging.warning("Recovering from errors: %s", self.state["errors"])
            self.state["memory"]["last_error"] = self.state["errors"][-1]

    def run(self) -> Dict[str, Any]:
        logging.info("Master orchestrator START")

        self.execute_agent("reader")
        self.execute_agent("classifier")
        self.execute_agent("rag")
        self.execute_agent("decision")

        branch_results = self.route_branch()
        self.state["branch_results"] = [result.output for result in branch_results if result.success]

        self.execute_agent("notification")
        self.recover()

        logging.info("Master orchestrator END")
        return {
            "state": self.state,
            "notification": self.state.get("notification"),
            "branch_results": self.state.get("branch_results"),
        }


if __name__ == "__main__":
    orchestrator = MasterOrchestrator(upload_dir="user_uploads")
    output = orchestrator.run()
    print("Orchestration result:")
    print(output)
