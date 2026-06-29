from langchain_ollama import OllamaEmbeddings
from config import OLLAMA_BASE_URL, EMBED_MODEL

def get_embeddings():
    return OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=EMBED_MODEL)