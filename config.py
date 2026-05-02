"""Settings loaded from environment variables."""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    rag_url: str = os.getenv("RAG_SERVICE_URL", "http://localhost:8001")
    cc_api_url: str = os.getenv("CC_API_URL", "http://localhost:8000")
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")
    langfuse_base_url: str = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    port: int = int(os.getenv("PORT", "8002"))


settings = Settings()
