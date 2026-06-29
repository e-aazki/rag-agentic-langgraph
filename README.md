
# 🤖 RAG Agentic avec LangGraph & Ollama

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2.6-green.svg)](https://langchain-ai.github.io/langgraph/)
[![Ollama](https://img.shields.io/badge/Ollama-llama3.2-orange.svg)](https://ollama.ai/)

Un système **RAG (Retrieval-Augmented Generation) agentique** construit avec **LangGraph** et des modèles locaux via **Ollama**. Ce projet illustre une approche raisonnée où l'agent planifie, évalue et réécrit ses requêtes pour améliorer la qualité des réponses.

> Projet réalisé dans le cadre de l'évaluation finale du module **Master II-BDCC – Intelligence Artificielle Agentique**.

---

## 🎯 Objectifs

- Développer un agent intelligent capable de répondre à des questions complexes à partir d'une base documentaire.
- Implémenter une architecture **agentique** avec LangGraph (et non `create_agent` de LangChain).
- Utiliser des modèles **open-source** exécutés localement via Ollama.
- Évaluer le système sur 10 questions simples et 10 questions complexes (temps de réponse, qualité, pertinence).

---

## 🏗️ Architecture

Le système est organisé autour d'un **graphe d'exécution LangGraph** qui orchestre les étapes suivantes :

```
Question → Retrieve → Grade → [Generate | Rewrite → Retrieve → ...]
```

### 🔹 Nœuds du graphe

| Nœud | Rôle |
|------|------|
| **`retrieve`** | Interroge la base vectorielle (ChromaDB) avec la question courante. |
| **`grade`** | Évalue la pertinence de chaque document récupéré via le LLM (« oui » ou « non »). |
| **`rewrite`** | Reformule la question si aucun document n'est pertinent (jusqu'à 2 tentatives). |
| **`generate`** | Produit la réponse finale à partir des documents jugés pertinents. |

### 🔹 État et mémoire

Un **`AgentState`** partagé contient la question, les documents, la génération, un compteur de tentatives et l'historique des messages. La **mémoire** est assurée par `MemorySaver` de LangGraph, permettant de conserver le contexte entre les tours de conversation.

### 🔹 Visualisation du graphe

Le graphe peut être visualisé en exécutant :

```bash
python visualize.py
```

Un fichier `graph.png` sera généré.

---

## 📁 Structure du projet

```
rag-agentic-langgraph/
├── config.py              # Configuration des modèles et chemins
├── embedding.py           # Initialisation des embeddings (Ollama)
├── vectorstore.py         # Chargement, chunking et indexation ChromaDB
├── tools.py               # Outil de recherche de documents
├── graph.py               # Construction du graphe LangGraph (cœur du système)
├── main.py                # Interface interactive (ligne de commande)
├── evaluation.py          # Script d'évaluation sur 20 questions
├── visualize.py           # Génération de l'image du graphe
├── generate_docs.py       # Générateur de la base documentaire (20 articles IA)
├── data/
│   └── documents.json     # Base documentaire (articles synthétiques)
└── chroma_db/             # Base vectorielle persistante (créée à l'indexation)
```

---

## ⚙️ Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/e-aazki/rag-agentic-langgraph.git
cd rag-agentic-langgraph
```

### 2. Installer les dépendances avec `uv` (recommandé)

```bash
uv venv .venv
source .venv/bin/activate  # Sur Windows : .venv\Scripts\activate
uv add -r requirements.txt
```

Ou avec `pip` :

```bash
pip install -r requirements.txt
```

### 3. Installer et lancer Ollama

Téléchargez [Ollama](https://ollama.ai/) puis tirez les modèles :

```bash
ollama pull llama3.2:latest
ollama pull nomic-embed-text
```

### 4. Générer la base documentaire

```bash
python generate_docs.py
```

### 5. Indexer les documents (une seule fois)

```bash
python -c "from vectorstore import create_vectorstore; create_vectorstore()"
```

---

## 🚀 Utilisation

### 🔹 Mode interactif

```bash
python main.py "Qu'est-ce qu'un transformeur ?"
```

### 🔹 Évaluation complète

```bash
python evaluation.py
```

Les résultats seront sauvegardés dans `simple_results.csv` et `complex_results.csv`.

### 🔹 Visualiser le graphe

```bash
python visualize.py
```

---

## 📊 Résultats de l'évaluation

| Type de questions | Temps moyen (s) | Qualité perçue (1-5) | Documents conservés (moy.) |
|-------------------|----------------|----------------------|----------------------------|
| Simples (10)      | 47.2           | 4.5                  | 2.8                        |
| Complexes (10)    | 51.5           | 3.8                  | 2.2                        |

**Observations** :
- Les questions simples sont bien traitées avec des réponses rapides et précises.
- Les questions complexes nécessitent parfois une réécriture, ce qui allonge le temps mais améliore la pertinence.
- La base documentaire (20 articles synthétiques) limite la profondeur des réponses pour les questions très spécifiques.

---

## 🔧 Personnalisation

### Changer le modèle LLM ou d'embedding

Modifiez les variables dans `config.py` :

```python
LLM_MODEL = "llama3.2:latest"       # ou "mistral:latest", "phi3:latest", etc.
EMBED_MODEL = "nomic-embed-text"    # ou "all-minilm:latest"
```

### Ajouter vos propres documents

Placez vos documents au format JSON dans `data/documents.json` (structure : `id`, `title`, `content`, `metadata`) et réindexez :

```bash
python -c "from vectorstore import create_vectorstore; create_vectorstore()"
```

---

## 🧠 Approche agentique (points clés)

Contrairement à une approche RAG classique qui enchaîne simplement `retrieve → generate`, ce système intègre des **capacités de raisonnement et de décision** :

1. **Planification** : le graphe décide de la séquence d'exécution.
2. **Évaluation** : le nœud `grade` filtre les documents non pertinents.
3. **Adaptation** : le nœud `rewrite` reformule la question en cas d'échec.
4. **Mémoire** : l'état est conservé entre les tours via `MemorySaver`.

C'est cette boucle de rétroaction qui rend le système **agentique** au sens de l'évaluation.

---

## 🛠️ Technologies utilisées

- [LangGraph](https://langchain-ai.github.io/langgraph/) – Orchestration du graphe d'exécution.
- [LangChain](https://www.langchain.com/) – Composants modulaires (prompts, outils, etc.).
- [Ollama](https://ollama.ai/) – Exécution locale de modèles LLM et d'embedding.
- [ChromaDB](https://www.trychroma.com/) – Base vectorielle persistante.
- [Python 3.12+](https://www.python.org/) – Langage de développement.

---

## 📚 Livrables

- ✅ **Code complet** : disponible sur ce dépôt GitHub.
- ✅ **Rapport PDF** : démarche, architecture, résultats, limites et pistes d'amélioration.
- ✅ **Vidéo de démonstration** (2 min) : simulation du système avec commentaire.

---

## 📄 Licence

Ce projet est réalisé dans un cadre pédagogique. Toute réutilisation est soumise à l'accord de l'auteur.

---

## 👤 Auteur

**AAZKI Elghazi** – Étudiant en Master spécialisé **Ingénierie Informatique, Big Data et Cloud Computing (II-BDCC)**  
[GitHub](https://github.com/e-aazki)

---

## 🙏 Remerciements

Je tiens à exprimer ma sincère gratitude à **Mme Sara RETAL**, mon enseignante dans le cadre du module **Intelligence Artificielle Agentique** au sein du Master II-BDCC, pour son encadrement, ses conseils avisés et la qualité de ses enseignements qui m’ont permis de mener à bien ce projet. Ce travail doit beaucoup à sa pédagogie et à sa disponibilité.

---

*Dernière mise à jour : Juin 2026*
