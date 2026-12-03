import os

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

SUPPORTED_PROVIDERS = ("openai", "google", "ollama")


def get_provider(env_var: str = "LLM_PROVIDER") -> str:
    """Resolve and validate the configured provider from environment variables."""
    provider = os.getenv(env_var) or os.getenv("LLM_PROVIDER", "openai")
    normalized = provider.strip().lower()
    if normalized not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Provedor inválido '{provider}'. Opções suportadas: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    return normalized


def get_collection_name() -> str:
    """Return the pgvector collection name shared between ingestion and search."""
    return (
        os.getenv("PG_VECTOR_COLLECTION_NAME")
        or os.getenv("PGVECTOR_COLLECTION")
        or "desafio_collection"
    )


def _get_ollama_num_gpu() -> int | None:
    """Return optional OLLAMA_NUM_GPU (e.g. 0 to force CPU) from environment."""
    value = os.getenv("OLLAMA_NUM_GPU")
    if value is None or value.strip() == "":
        return None
    return int(value)


def get_embeddings(provider: str | None = None):
    """Instantiate the embeddings model for the selected provider."""
    selected = provider or get_provider("EMBEDDING_PROVIDER")

    if selected == "openai":
        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
    if selected == "google":
        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001")
        )
    if selected == "ollama":
        return OllamaEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            num_gpu=_get_ollama_num_gpu(),
        )

    raise ValueError(f"Provedor de embeddings não suportado: {selected}")


def get_chat_model(provider: str | None = None):
    """Instantiate the chat LLM for the selected provider."""
    selected = provider or get_provider("CHAT_PROVIDER")

    if selected == "openai":
        return ChatOpenAI(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-5-nano"),
            temperature=0,
        )
    if selected == "google":
        return ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_CHAT_MODEL", "gemini-2.5-flash"),
            temperature=0,
        )
    if selected == "ollama":
        return ChatOllama(
            model=os.getenv("OLLAMA_CHAT_MODEL", "mistral:latest"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            num_gpu=_get_ollama_num_gpu(),
        )

    raise ValueError(f"Provedor de chat não suportado: {selected}")
