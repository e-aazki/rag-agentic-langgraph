from langchain.tools import tool

@tool
def retrieve_documents(query: str):
    """Recherche des documents pertinents pour la question posée."""
    from vectorstore import get_retriever
    retriever = get_retriever()
    docs = retriever.invoke(query)
    return docs