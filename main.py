import sys
from graph import graph
from langgraph.graph import StateGraph

def run_agent(question: str, thread_id: str = "1"):
    """Exécute l'agent sur une question donnée."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {"question": question, "messages": [], "documents": [], "generation": "", "retries": 0}
    for event in graph.stream(initial_state, config):
        for node, output in event.items():
            if node == "generate" and "generation" in output:
                return output["generation"]
    return "Aucune réponse générée."

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Qu'est-ce que le RAG ?"
    print("Question:", question)
    answer = run_agent(question)
    print("Réponse:", answer)