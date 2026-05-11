from pathlib import Path
from typing import List


class UserUploads:
    """Manage user-uploaded incident files for analysis."""

    SUPPORTED_EXTENSIONS = {".txt", ".json", ".syslog"}

    def __init__(self, upload_dir: str | Path = "user_uploads"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def get_supported_extensions(self) -> List[str]:
        return sorted(self.SUPPORTED_EXTENSIONS)

    def is_supported(self, path: str | Path) -> bool:
        return Path(path).suffix.lower() in self.SUPPORTED_EXTENSIONS

    def list_uploads(self) -> List[Path]:
        return [p for p in self.upload_dir.iterdir() if p.is_file() and self.is_supported(p)]

    def add_file(self, source_path: str | Path) -> Path:
        source = Path(source_path)
        if not source.exists() or not source.is_file():
            raise FileNotFoundError(f"Source file does not exist: {source}")
        if not self.is_supported(source):
            raise ValueError(f"Unsupported file type: {source.suffix}")

        destination = self.upload_dir / source.name
        destination.write_bytes(source.read_bytes())
        return destination
