import operator
from typing import Annotated, TypedDict, List
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import OllamaLLM                   # <-- nouveau
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from config import OLLAMA_BASE_URL, LLM_MODEL
from tools import retrieve_documents

# ===== Définition du State =====
class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    question: str
    documents: List[Document]
    generation: str
    retries: int

# ===== Modèles LLM =====
llm = OllamaLLM(base_url=OLLAMA_BASE_URL, model=LLM_MODEL, temperature=0)

# ===== Nœuds du graphe =====

def retrieve_node(state: AgentState):
    question = state["question"]
    docs = retrieve_documents.invoke(question)
    return {"documents": docs}

def grade_documents_node(state: AgentState):
    question = state["question"]
    docs = state["documents"]
    prompt = ChatPromptTemplate.from_template(
        "Évaluez si le document suivant est pertinent pour répondre à la question : '{question}'\n"
        "Document : {doc}\n"
        "Répondez uniquement par 'oui' ou 'non'."
    )
    graded_docs = []
    for doc in docs:
        response = llm.invoke(prompt.format(question=question, doc=doc.page_content[:300]))
        if "oui" in response.lower():
            graded_docs.append(doc)
    retries = state.get("retries", 0)
    if not graded_docs:
        retries += 1
    return {"documents": graded_docs, "retries": retries}

def generate_node(state: AgentState):
    question = state["question"]
    docs = state["documents"]
    context = "\n\n".join([doc.page_content for doc in docs]) if docs else "Aucun document pertinent trouvé."
    prompt = ChatPromptTemplate.from_template(
        "Vous êtes un assistant expert. Répondez à la question en vous basant uniquement sur le contexte fourni.\n"
        "Contexte :\n{context}\n\n"
        "Question : {question}\n"
        "Réponse :"
    )
    response = llm.invoke(prompt.format(context=context, question=question))
    return {"generation": response}

def rewrite_node(state: AgentState):
    question = state["question"]
    prompt = ChatPromptTemplate.from_template(
        "Reformulez la question suivante pour la rendre plus précise et susceptible de trouver des documents pertinents :\n"
        "Question originale : {question}\n"
        "Nouvelle question :"
    )
    new_question = llm.invoke(prompt.format(question=question))
    return {"question": new_question.strip()}

def should_continue(state: AgentState):
    if not state["documents"] and state.get("retries", 0) < 2:
        return "rewrite"
    else:
        return "generate"

# ===== Construction du graphe =====
builder = StateGraph(AgentState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("grade", grade_documents_node)
builder.add_node("generate", generate_node)
builder.add_node("rewrite", rewrite_node)

builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", should_continue, {
    "rewrite": "rewrite",
    "generate": "generate"
})
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)