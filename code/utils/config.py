"""Configuration loader for provider-agnostic LLM and dataset settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _find_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration for evidence engine, LLM provider, and trace paths."""

    repo_root: Path
    dataset_dir: Path
    trace_dir: Path
    output_csv: Path
    llm_provider: str
    llm_model: str
    llm_multimodal_model: str
    llm_temperature: float
    llm_max_tokens: int
    openai_base_url: str | None

    @classmethod
    def from_env(cls, repo_root: Path | None = None) -> "AppConfig":
        """Load configuration from environment variables and optional code/.env."""
        root = repo_root.resolve() if repo_root else _find_repo_root()
        _load_dotenv_if_present(root / "code" / ".env")
        _load_dotenv_if_present(root / ".env")

        def _resolve_path(raw: str) -> Path:
            p = Path(raw)
            return p if p.is_absolute() else (root / p).resolve()

        return cls(
            repo_root=root,
            dataset_dir=_resolve_path(os.environ.get("DATASET_DIR", "dataset")),
            trace_dir=_resolve_path(os.environ.get("TRACE_DIR", "code/traces")),
            output_csv=_resolve_path(os.environ.get("OUTPUT_CSV", "output.csv")),
            llm_provider=os.environ.get("LLM_PROVIDER", "gemini").strip().lower(),
            llm_model=os.environ.get("LLM_MODEL", "gemini-3.8-flash").strip(),
            llm_multimodal_model=os.environ.get(
                "LLM_MULTIMODAL_MODEL", "gemini-3.8-flash"
            ).strip(),
            llm_temperature=float(os.environ.get("LLM_TEMPERATURE", "0.0")),
            llm_max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "4096")),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or None,
        )

    def get_api_key(self, provider: str | None = None) -> str | None:
        """Return the configured API key for the active or requested provider."""
        target = (provider or self.llm_provider).lower()
        key_map = {
            "openai": "OPENAI_API_KEY",
            "openai_compatible": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        env_name = key_map.get(target)
        if not env_name:
            return None
        val = os.environ.get(env_name, "").strip()
        return val or None
