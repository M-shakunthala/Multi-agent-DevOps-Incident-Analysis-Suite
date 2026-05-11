from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI

from config import init_client, MODEL
from preprocessing import LogChunk, LogPreprocessor


@dataclass
class Document:
    chunk: LogChunk
    vector: List[float]


class RAGEngine:
    """Retrieval-Augmented Generation pipeline for incident logs."""

    def __init__(self, upload_dir: str | Path = "user_uploads", store_dir: str | Path = "rag_store"):
        self.upload_dir = Path(upload_dir)
        self.store_dir = Path(store_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.upload_preprocessor = LogPreprocessor(upload_dir=self.upload_dir)
        self.store_preprocessor = LogPreprocessor(upload_dir=self.store_dir)
        self.client = None
        self.index: List[Document] = []

    def _get_client(self):
        if self.client is None:
            self.client = init_client()
        return self.client

    def _embed_text(self, text: str) -> List[float]:
        client = self._get_client()
        if client is None:
            raise RuntimeError("OpenRouter client is not initialized.")

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return response.data[0].embedding

    def ingest(self) -> int:
        """Ingest historical RAG store files and build the vector index."""
        self.index = []
        files = self.store_preprocessor.list_upload_files()
        for path in files:
            chunks = self.store_preprocessor.preprocess_file(path)
            for chunk in chunks:
                vector = self._embed_text(chunk.text)
                self.index.append(Document(chunk=chunk, vector=vector))
        return len(self.index)

    def add_history_file(self, path: Path) -> Path:
        destination = self.store_dir / path.name
        destination.write_bytes(path.read_bytes())
        return destination

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        a_arr = np.array(a, dtype=float)
        b_arr = np.array(b, dtype=float)
        if np.linalg.norm(a_arr) == 0 or np.linalg.norm(b_arr) == 0:
            return 0.0
        return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[LogChunk, float]]:
        """Perform vector search and return the most relevant incident chunks."""
        if not self.index:
            raise RuntimeError("Index is empty. Call ingest() before retrieve().")

        query_vector = self._embed_text(query)
        scored = [
            (doc.chunk, self._cosine_similarity(query_vector, doc.vector))
            for doc in self.index
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def build_context(self, results: List[Tuple[LogChunk, float]]) -> str:
        """Assemble retrieved chunks into a prompt context for agents."""
        context_blocks = []
        for chunk, score in results:
            metadata = chunk.metadata.copy()
            metadata["similarity_score"] = score
            block = (
                f"Source: {chunk.source_path.name}\n"
                f"Chunk: {chunk.chunk_index}\n"
                f"Metadata: {metadata}\n"
                f"Content:\n{chunk.text}\n"
                "---\n"
            )
            context_blocks.append(block)
        return "\n".join(context_blocks)

    def query(self, user_query: str, top_k: int = 5) -> Dict[str, Any]:
        """Run the full RAG flow for a query."""
        retrieved = self.retrieve(user_query, top_k=top_k)
        context = self.build_context(retrieved)

        return {
            "query": user_query,
            "context": context,
            "retrieved": [
                {"source": chunk.source_path.name, "chunk_index": chunk.chunk_index, "score": score}
                for chunk, score in retrieved
            ],
        }


if __name__ == "__main__":
    engine = RAGEngine()
    count = engine.ingest()
    print(f"Indexed {count} log chunks for RAG retrieval.")
    sample_query = "investigate recent syslog errors"
    result = engine.query(sample_query)
    print("\nRetrieved context:\n")
    print(result["context"])
