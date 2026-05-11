import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class LogChunk:
    source_path: Path
    chunk_index: int
    text: str
    metadata: Dict[str, Any]


class LogPreprocessor:
    SUPPORTED_EXTENSIONS = {".txt", ".json", ".jsonl", ".log", ".syslog"}
    TIMESTAMP_PATTERNS = [
        r"(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)",
        r"(?P<ts>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})",
        r"(?P<ts>\w{3} \d{1,2} \d{2}:\d{2}:\d{2})",
        r"(?P<ts>\d{2}:\d{2}:\d{2})",
    ]
    LOG_LEVEL_PATTERN = re.compile(r"\b(?P<level>DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL)\b", re.IGNORECASE)

    def __init__(self, upload_dir: str | Path = "user_uploads"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def list_upload_files(self) -> List[Path]:
        return [
            path for path in self.upload_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]

    def read_file(self, path: Path) -> str:
        if path.suffix.lower() == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                return self._json_to_text(data)
            except json.JSONDecodeError:
                return path.read_text(encoding="utf-8", errors="replace")
        return path.read_text(encoding="utf-8", errors="replace")

    def _json_to_text(self, data: Any, parent_key: str = "") -> str:
        lines: List[str] = []
        if isinstance(data, dict):
            for key, value in data.items():
                lines.append(f"{parent_key}{key}: {self._json_to_text(value, parent_key='')}")
        elif isinstance(data, list):
            for item in data:
                lines.append(self._json_to_text(item, parent_key=parent_key))
        else:
            lines.append(str(data))
        return "\n".join([line for line in lines if line])

    def normalize_timestamps(self, text: str) -> str:
        def replace(match: re.Match) -> str:
            timestamp = match.group("ts")
            parsed = self._parse_timestamp(timestamp)
            if parsed:
                return parsed.isoformat()
            return timestamp

        for pattern in self.TIMESTAMP_PATTERNS:
            text = re.sub(pattern, replace, text)
        return text

    def _parse_timestamp(self, timestamp: str) -> Optional[datetime]:
        candidates = [
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%b %d %H:%M:%S",
            "%H:%M:%S",
        ]
        for fmt in candidates:
            try:
                return datetime.strptime(timestamp, fmt)
            except ValueError:
                continue
        return None

    def normalize_formats(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\t+", " ", text)
        text = re.sub(r" +", " ", text)
        text = re.sub(r"\[(INFO|WARN|WARNING|ERROR|DEBUG|CRITICAL)\]", r"\1", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*\|\s*", " | ", text)
        return text.strip()

    def clean_log_text(self, text: str) -> str:
        text = self.normalize_formats(text)
        text = self.normalize_timestamps(text)
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        return text

    def extract_metadata(self, text: str, source_path: Path) -> Dict[str, Any]:
        lines = [line for line in text.splitlines() if line]
        level_counts: Dict[str, int] = {}
        timestamps: List[str] = []

        for line in lines:
            level_match = self.LOG_LEVEL_PATTERN.search(line)
            if level_match:
                level = level_match.group("level").upper()
                level_counts[level] = level_counts.get(level, 0) + 1
            for pattern in self.TIMESTAMP_PATTERNS:
                match = re.search(pattern, line)
                if match:
                    parsed = self._parse_timestamp(match.group("ts"))
                    if parsed:
                        timestamps.append(parsed.isoformat())
                        break

        return {
            "source": str(source_path.name),
            "total_lines": len(lines),
            "levels": level_counts,
            "first_timestamp": min(timestamps) if timestamps else None,
            "last_timestamp": max(timestamps) if timestamps else None,
        }

    def chunk_text(self, text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
        tokens = text.split()
        if len(tokens) <= chunk_size:
            return [text]

        chunks: List[str] = []
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk = " ".join(tokens[start:end])
            chunks.append(chunk)
            start = end - overlap if end < len(tokens) else end
        return chunks

    def preprocess_file(self, path: Path) -> List[LogChunk]:
        raw_text = self.read_file(path)
        clean_text = self.clean_log_text(raw_text)
        metadata = self.extract_metadata(clean_text, path)
        chunks = self.chunk_text(clean_text)

        return [
            LogChunk(
                source_path=path,
                chunk_index=index,
                text=chunk,
                metadata={**metadata, "chunk_index": index, "chunk_size": len(chunk.split())},
            )
            for index, chunk in enumerate(chunks)
        ]

    def preprocess_all(self) -> List[LogChunk]:
        chunks: List[LogChunk] = []
        for path in self.list_upload_files():
            chunks.extend(self.preprocess_file(path))
        return chunks
