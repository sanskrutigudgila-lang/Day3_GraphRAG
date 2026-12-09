import os

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("MODEL", "anthropic/claude-sonnet-5.5")
API_KEY = os.getenv("OPENROUTER_API_KEY", "")
DATA_DIR = os.getenv("DATA_DIR", "./data")

# Hyperparameters (shown in the UI via /stats)
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))        # chars per chunk at ingestion
INGEST_WORKERS = int(os.getenv("INGEST_WORKERS", "4"))   # parallel extraction calls
HOPS = int(os.getenv("HOPS", "2"))                       # graph expansion depth
MAX_TRIPLES = int(os.getenv("MAX_TRIPLES", "60"))        # facts passed to the generator
TOP_CHUNKS = int(os.getenv("TOP_CHUNKS", "6"))           # passages passed from graph hits
KEYWORD_K = int(os.getenv("KEYWORD_K", "3"))             # passages in keyword fallback
