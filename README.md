# Puls-Events – POC RAG avec OpenAgenda, FAISS et MistralAI

Ce projet met en place un **système RAG (Retrieval-Augmented Generation)** permettant de rechercher des événements culturels (source : **OpenAgenda**) et de générer des réponses personnalisées grâce au modèle **MistralAI**.
Le POC inclut :

* pipeline complet de collecte → preprocessing → vectorisation → chatbot
* évaluation du modèle
* tests unitaires
* interface CLI de démonstration.

---

# Structure du projet

```
.
├── query_open_agenda.py           # Requête API OpenAgenda → Parquet (raw_events.parquet)
├── preprocess.py                  # Nettoyage + transformation → preprocessed_documents.jsonl
├── build_vectorstore.py           # Chunking + embeddings Mistral + index FAISS
├── rag_core.py                    # Logique complète du RAG (retrieval + filtrage temporel + LLM)
├── chat_cli.py                    # Chatbot interactif (CLI)
│
├── build_qs.py                    # Génération jeu de données de questions-réponses annotées
├── evaluate_model.py              # Passage du RAG sur les questions annotées → résultats
├── similarity_tests.py            # Calcul similarité sémantique (evaluation)
│
├── tests_vectorstore_data.py      # Tests unitaires sur la qualité des données vectorisées
│
├── data/                          # Parquet, JSONL prétraités, index FAISS, dataset QS, résultats
├── .env                           # Variables d’environnement (clé Mistral)
├── requirements.txt               # Dépendances du projet
└── README.md
```

---

# Prérequis

* Python **3.10+**
* Environnement virtuel recommandé
* Une clé API MistralAI

Créer le venv :

```bash
python3 -m venv venv
source venv/bin/activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

---

# Fichier `.env`

Créer un fichier `.env` à la racine :

```
MISTRAL_API_KEY=...
VECTORSTORE_DIR=...
CHAT_MODEL=...
EMBED_MODEL=...
```

Puis charger automatiquement :

```python
from dotenv import load_dotenv
load_dotenv()
```

---

# Pipeline complet

## 1) **Récupérer les données OpenAgenda**

Exécuter :

```bash
python query_open_agenda.py
```

Ce script :

* interroge OpenAgenda
* filtre par INSEE + événements récents (< 1 an)
* nettoie les colonnes trop vides
* exporte en Parquet : `data/raw_events.parquet`

---

## 2) **Préprocessing**

```bash
python preprocess.py
```

Ce script :

* nettoie les textes
* construit page_content
* convertit les dates
* exporte un JSONL structuré :
  `data/preprocessed_documents.jsonl`

Format :

```json
{"page_content": "...", "metadata": {...}}
```

---

## 3) **Créer la base vectorielle FAISS**

```bash
python build_vectorstore.py
```

Ce script :

* charge les documents JSONL
* découpe en chunks
* vectorise chaque chunk avec **MistralAI Embeddings**
* construit un index FAISS
* sauvegarde dans `data/vectorstore/`

---

## 4) **Chatbot (CLI)**

```bash
python chat_cli.py
```

Ce chatbot :

* récupère les chunks pertinents via FAISS
* interprète les expressions temporelles ("ce week-end", "demain", "en décembre", etc.)
* filtre les événements par date
* génère une réponse avec **Mistral Medium**
* affiche les sources

---

# Tests unitaires sur la qualité des données vectorisées

Réexécute :

```bash
pytest tests_vectorstore_data.py -q
```

Ce test vérifie :

* que tous les événements indexés sont bien en **INSEE 69123 / Lyon**
* que toutes les dates sont **< 1 an** par rapport à la date d’extraction.

---

# Évaluation du modèle

## 1) Générer un dataset annoté (humain ou semi-automatique)

```bash
python build_qs.py
```

Produit :
`data/evaluation_dataset.jsonl`

Chaque ligne :

```json
{"question": "...", "expected_answer": "..."}
```

---

## 2) Passer le RAG sur ces questions

```bash
python evaluate_model.py
```

Produit :
`data/evaluation_results.jsonl` avec les réponses du modèle.

---

## 3) Calculer une similarité sémantique

```bash
python similarity_tests.py
```

Résultat : un score entre 0 et 1 pour chaque question.

Exemple :

```
{"question": "...", "semantic_similarity": 0.87}
```

---

# Fonctionnement du RAG

Le fichier `rag_core.py` contient la logique complète :

* chargement FAISS + embeddings Mistral (lazy singleton)
* extraction des expressions temporelles :

  * "ce week-end"
  * "aujourd’hui"
  * "demain"
  * "semaine prochaine"
  * mois ("en septembre", etc.)
* filtrage strict des événements par date réelle (Paris → UTC → Paris)
* construction du contexte
* prompt structuré
* génération via Mistral

Il s’utilise partout via :

```python
from rag_core import answer
print(answer("Quels événements ce week-end ?"))
```

---

# Démo live

Lancer :

```bash
python chat_cli.py
```

Exemples :

```
Vous : que puis-je faire ce week-end avec des enfants ?
Bot  : ...
```

---