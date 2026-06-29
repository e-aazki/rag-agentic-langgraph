import json
import random

topics = [
    "Les réseaux de neurones convolutionnels",
    "L'apprentissage par renforcement",
    "Les modèles de langage de grande taille (LLM)",
    "Les embeddings en NLP",
    "Le fine-tuning des modèles pré-entraînés",
    "Les systèmes de recommandation",
    "Le traitement du langage naturel",
    "Les bases de données vectorielles",
    "Les agents conversationnels",
    "L'éthique de l'IA",
    "Les architectures Transformer",
    "Le deep learning",
    "Les GPU pour l'IA",
    "Les frameworks comme PyTorch et TensorFlow",
    "Les techniques de régularisation",
    "Les méthodes d'optimisation (SGD, Adam)",
    "Les fonctions d'activation (ReLU, Sigmoid)",
    "Les couches de normalisation",
    "Les modèles génératifs (GANs)",
    "Les modèles de séquence à séquence"
]

def generate_docs():
    docs = []
    for i, topic in enumerate(topics):
        content = f"{topic} : Ceci est un article synthétique. " + " ".join([f"Information {j+1} sur {topic}." for j in range(3)])
        docs.append({
            "id": f"doc{i+1}",
            "title": topic,
            "content": content,
            "metadata": {"source": "generated"}
        })
    return docs

if __name__ == "__main__":
    with open("data/documents.json", "w", encoding="utf-8") as f:
        json.dump(generate_docs(), f, indent=2, ensure_ascii=False)
    print("Documents générés dans data/documents.json")