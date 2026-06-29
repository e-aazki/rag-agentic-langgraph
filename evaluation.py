import time
import pandas as pd
from main import run_agent

simple_questions = [
    "Qu'est-ce qu'un transformer ?",
    "Qui a proposé le modèle GPT ?",
    "À quoi sert un vecteur en NLP ?",
    "Qu'est-ce que le fine-tuning d'un modèle pré-entraîné ?",
    "Quel est le rôle des bases de données vectorielles dans le RAG ?",
    "Qu'est-ce qu'un réseau de neurones convolutionnel ?",
    "À quoi sert la fonction d'activation ReLU ?",
    "Quelle est la différence entre SGD et Adam ?",
    "Qu'est-ce que l'apprentissage par renforcement ?",
    "Qu'est-ce qu'un modèle génératif (GAN) ?"
]

complex_questions = [
    "Comment les mécanismes d'attention aident-ils à résoudre le problème de la dépendance à long terme dans les séquences ?",
    "Quelles sont les différences entre le fine-tuning et le RAG pour l'adaptation des modèles de langage ?",
    "Comment les embeddings sémantiques améliorent-ils la recherche d'information par rapport aux méthodes traditionnelles ?",
    "Quels sont les avantages et limites des modèles de langage de grande taille (LLM) pour les agents conversationnels ?",
    "En quoi les architectures Transformer ont-elles révolutionné le traitement du langage naturel ?",
    "Comparer les techniques de régularisation (dropout, L2) pour éviter le surapprentissage.",
    "Comment les GPU accélèrent-ils l'entraînement des modèles de deep learning ?",
    "Quelles sont les implications éthiques de l'utilisation des LLM dans les systèmes de recommandation ?",
    "Comparer les modèles de séquence à séquence et les Transformers pour la traduction automatique.",
    "Comment les couches de normalisation (BatchNorm, LayerNorm) améliorent-elles la stabilité de l'entraînement des réseaux profonds ?"
]

def evaluate(questions, label):
    results = []
    for q in questions:
        start = time.time()
        answer = run_agent(q, thread_id=f"{label}_{len(results)}")
        duration = time.time() - start
        # On peut ajouter un score de pertinence manuel ou via LLM
        results.append({
            "question": q,
            "answer": answer,
            "time": duration,
            "documents_count": 0  # à récupérer du state si besoin
        })
    return pd.DataFrame(results)

simple_df = evaluate(simple_questions, "simple")
complex_df = evaluate(complex_questions, "complex")
print("Simple questions - moyenne temps:", simple_df["time"].mean())
print("Complex questions - moyenne temps:", complex_df["time"].mean())
# Sauvegarde pour analyse
simple_df.to_csv("simple_results.csv")
complex_df.to_csv("complex_results.csv")