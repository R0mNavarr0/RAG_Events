"""
Construction par batch de l'index vectoriel FAISS à partir des documents prétraités.

Pipeline :
1. Chargement des documents JSONL (1 événement = 1 document).
2. Découpage en chunks textuels (`RecursiveCharacterTextSplitter`).
3. Déduplication des chunks strictement identiques.
4. Vectorisation par batch avec MistralAIEmbeddings et insertion dans FAISS.
5. Sauvegarde régulière de l'index (checkpoints) puis sauvegarde finale.

Ce script est pensé pour :
- limiter la charge sur l'API Mistral (batchs contrôlés),
- permettre de reprendre facilement si besoin grâce aux sauvegardes fréquentes.
"""

import os, json, hashlib, time
from typing import List, Dict
from langchain.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
INPUT_JSONL = "./data/preprocessed_documents.jsonl"
OUTPUT_DIR = "./data/vectorstore"

BATCH = 124           # ajuste 64–256 selon ta latence
SAVE_EVERY = 5         # sauvegarde toutes les 5 batches
CHUNK_SIZE = 1000      # un peu plus grand -> moins de chunks
CHUNK_OVERLAP = 80


def load_docs(path: str) -> List[Dict]:
    """
    Charge les documents prétraités depuis un fichier JSONL.

    Chaque ligne du fichier doit contenir un objet JSON de la forme :
    {"page_content": "...", "metadata": {...}}.

    Args:
        path (str): Chemin vers le fichier JSONL.

    Returns:
        list[dict]: Liste de documents bruts (dictionnaires).
    """
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    return docs

def chunk_documents(raw_docs: List[Dict]) -> List[Document]:
    """
    Découpe les documents bruts en chunks de texte adaptés au RAG.

    Utilise un `RecursiveCharacterTextSplitter` avec :
    - une longueur cible CHUNK_SIZE,
    - un chevauchement CHUNK_OVERLAP,
    - des séparateurs hiérarchisés (paragraphes, phrases, espaces, etc.).

    Chaque chunk hérite des métadonnées de l'événement et se voit ajouter :
    - "chunk_id" : index du chunk pour cet événement,
    - "chunk_char_len" : longueur du chunk en caractères.

    Args:
        raw_docs (list[dict]): Liste de documents bruts issus du preprocessing.

    Returns:
        list[Document]: Liste de chunks `Document` prêts pour la vectorisation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: List[Document] = []
    for d in raw_docs:
        text = d["page_content"]
        meta = d["metadata"]
        for idx, chunk_text in enumerate(splitter.split_text(text)):
            out.append(Document(page_content=chunk_text, metadata={**meta, "chunk_id": idx, "chunk_char_len": len(chunk_text)}))
    return out

def dedupe_documents(docs: List[Document]) -> List[Document]:
    """
    Supprime les doublons exacts de chunks pour éviter des embeddings redondants.

    La déduplication se base sur le hash SHA-1 du champ `page_content`.
    Deux `Document` avec un contenu textuel strictement identique seront
    ramenés à un seul exemplaire.

    Args:
        docs (list[Document]): Liste de chunks potentiellement dupliqués.

    Returns:
        list[Document]: Liste de chunks uniques.
    """
    seen = set()
    uniq = []
    for d in docs:
        h = hashlib.sha1(d.page_content.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(d)
    return uniq

def build_faiss_index_in_batches(docs: List[Document], output_dir: str) -> FAISS:
    """
    Construit un index FAISS en vectorisant les documents par batch.

    Stratégie :
    - initialisation de l'index avec le premier batch (`FAISS.from_texts`) ;
    - ajout incrémental des batchs suivants (`add_texts`) ;
    - sauvegarde locale régulière (checkpoints) toutes les SAVE_EVERY itérations ;
    - sauvegarde finale de l'index FAISS.

    L'API MistralAIEmbeddings (`mistral-embed`) est utilisée pour
    générer les embeddings.

    Args:
        docs (list[Document]): Chunks à indexer.
        output_dir (str): Dossier de sortie pour l'index FAISS.

    Returns:
        FAISS: Instance du vectorstore FAISS construite.
    """
    assert MISTRAL_API_KEY and MISTRAL_API_KEY.strip(), "MISTRAL_API_KEY manquante"
    os.makedirs(output_dir, exist_ok=True)
    embeddings = MistralAIEmbeddings(model="mistral-embed", api_key=MISTRAL_API_KEY)

    # init sur le premier batch
    texts = [d.page_content for d in docs[:BATCH]]
    metas = [d.metadata for d in docs[:BATCH]]
    vs = FAISS.from_texts(texts, embeddings, metadatas=metas)

    # boucle sur le reste
    batch_idx = 1
    for i in range(BATCH, len(docs), BATCH):
        t0 = time.time()
        texts = [d.page_content for d in docs[i:i+BATCH]]
        metas = [d.metadata for d in docs[i:i+BATCH]]
        vs.add_texts(texts, metadatas=metas)
        dt = time.time() - t0
        print(f"Batch {batch_idx}: +{len(texts)} docs, {dt:.2f}s")
        batch_idx += 1
        if batch_idx % SAVE_EVERY == 0:
            vs.save_local(output_dir)
            print("Checkpoint enregistré.")

    vs.save_local(output_dir)
    return vs

def main():
    """
    Point d'entrée principal pour la construction de l'index FAISS.

    Étapes :
    1. Charger les documents prétraités depuis `preprocessed_documents.jsonl`.
    2. Générer les chunks textuels (`chunk_documents`).
    3. Supprimer les doublons exacts (`dedupe_documents`).
    4. Construire l'index FAISS par batch (`build_faiss_index_in_batches`).
    5. Afficher un résumé du nombre de chunks indexés.

    Exigences :
    - La variable d'environnement `MISTRAL_API_KEY` doit être définie (.env).
    - La variable `VECTORSTORE_DIR` doit pointer vers un dossier valide.
    """
    raw_docs = load_docs(INPUT_JSONL)
    chunks = chunk_documents(raw_docs)
    print(f"Chunks avant déduplication: {len(chunks)}")
    chunks = dedupe_documents(chunks)
    print(f"Chunks après déduplication:  {len(chunks)}")

    vectorstore = build_faiss_index_in_batches(chunks, OUTPUT_DIR)
    print(f"Index FAISS créé et stocké dans {OUTPUT_DIR}")
    print(f"{len(chunks)} chunks indexés")

if __name__ == "__main__":
    main()