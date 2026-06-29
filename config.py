import os
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = "llama3.2:latest"
EMBED_MODEL = "nomic-embed-text"
VECTOR_DB_PATH = "./chroma_db"
DOCUMENTS_PATH = "./data/documents.json"