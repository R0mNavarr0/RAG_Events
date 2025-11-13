import os, json, hashlib, time
from typing import List, Dict
from langchain.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
INPUT_JSONL = "data/preprocessed_documents.jsonl"
OUTPUT_DIR = os.getenv("VECTORSTORE_DIR")

BATCH = 124           # ajuste 64–256 selon ta latence
SAVE_EVERY = 5         # sauvegarde toutes les 5 batches
CHUNK_SIZE = 1000      # un peu plus grand -> moins de chunks
CHUNK_OVERLAP = 80


def load_docs(path: str) -> List[Dict]:
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    return docs

def chunk_documents(raw_docs: List[Dict]) -> List[Document]:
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
    """Supprime les doublons exacts de contenu pour éviter des embeddings inutiles."""
    seen = set()
    uniq = []
    for d in docs:
        h = hashlib.sha1(d.page_content.encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(d)
    return uniq

def build_faiss_index_in_batches(docs: List[Document], output_dir: str) -> FAISS:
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