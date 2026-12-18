"""Settings read from environment variables or a local .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOCS = DATA / "docs"
WORKSPACE = ROOT / "workspace"
DB_PATH = DATA / "agentforge.db"
SALES_DB = DATA / "sales.db"


def _load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()


class Settings:
    provider = os.getenv("LLM_PROVIDER", "mock").lower()
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    openai_base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    max_steps = int(os.getenv("MAX_STEPS", "6"))


settings = Settings()
for p in (DATA, DOCS, WORKSPACE):
    p.mkdir(parents=True, exist_ok=True)
