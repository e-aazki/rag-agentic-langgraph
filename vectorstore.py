# vectorstore.py
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config import VECTOR_DB_PATH, DOCUMENTS_PATH
from embedding import get_embeddings

def load_documents():
    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    all_chunks = []
    for doc in docs:
        chunks = text_splitter.split_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "id": doc["id"],
                        "title": doc["title"],
                        "chunk_id": i,
                        "source": doc["metadata"]["source"]
                    }
                )
            )
    return all_chunks

def create_vectorstore():
    chunks = load_documents()
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )
    vectorstore.persist()
    return vectorstore

def get_retriever():
    embeddings = get_embeddings()
    vectorstore = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})