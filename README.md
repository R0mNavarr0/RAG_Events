# Puls-Events — Système RAG pour la recommandation d’événements à Lyon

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
├── pipeline/
│   ├── query_open_agenda.py      # Récupération des données OpenAgenda
│   ├── preprocess.py             # Nettoyage + JSONL unifié
│   ├── build_vectorstore.py      # Construction FAISS (batchs + dédup)
│   ├── tests_vectorstore_data.py     # Tests unitaires de qualité des données vectorielles
│
├── evaluation/
│   ├── build_qs.py               # Génération questions/réponses annotées
│   ├── evaluate_model.py         # Exécution du RAG sur le dataset annoté
│   ├── similarity_tests.py       # Similarité sémantique GT vs modèle
│
├── pipeline.py                   # Pipeline complet (ETL + vectorstore + tests)
├── rag_core.py                   # Logique du RAG (retrieval + filtre temps + LLM)
├── chat_cli.py                   # Chatbot en ligne de commande
│
├── data/                         # Données sources, JSONL, index FAISS…
│
├── .env                          # Variables d'environnement (API keys)
├── requirements.txt              # Dépendances
├── README.md                     # Ce fichier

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

Exécuter :

```bash
python pipeline.py
```

## 1) **Récupérer les données OpenAgenda**

```bash
query_open_agenda.py
```

Ce script :

* interroge OpenAgenda
* filtre par INSEE + événements récents (< 1 an)
* nettoie les colonnes trop vides
* exporte en Parquet : `data/raw_events.parquet`

---

## 2) **Préprocessing**

```bash
preprocess.py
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
build_vectorstore.py
```

Ce script :

* charge les documents JSONL
* découpe en chunks
* vectorise chaque chunk avec **MistralAI Embeddings**
* construit un index FAISS
* sauvegarde dans `data/vectorstore/`

---

## 4) **Tests unitaires sur la qualité des données vectorisées**

```bash
tests_vectorstore_data.py -q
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

# Chatbot (CLI)

```bash
python chat_cli.py
```

Ce chatbot :

* récupère les chunks pertinents via FAISS
* interprète les expressions temporelles ("ce week-end", "demain", "en décembre", etc.)
* filtre les événements par date
* génère une réponse avec **Mistral Medium**
* affiche les sources

Exemples :

```
Vous : que puis-je faire ce week-end avec des enfants ?
Bot  : ...
```

---