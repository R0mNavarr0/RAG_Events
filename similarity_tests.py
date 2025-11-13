import json, os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")  # remplace plus tard
EMBED_MODEL = os.getenv("EMBED_MODEL")
EVAL_FILE = "./data/evaluation_results.jsonl"
OUT_FILE = "./data/evaluation_metrics.jsonl"

# --- Initialisation du modèle d'embedding Mistral ---
emb = MistralAIEmbeddings(model=EMBED_MODEL, api_key=MISTRAL_API_KEY)

# --- Chargement des résultats ---
rows = [json.loads(l) for l in open(EVAL_FILE, encoding="utf-8") if l.strip()]

scores = []
for r in rows:
    ref = r.get("expected_answer", "")
    hyp = r.get("model_answer", "")
    if not ref or not hyp:
        continue

    # Embeddings
    emb_ref = np.array(emb.embed_query(ref))
    emb_hyp = np.array(emb.embed_query(hyp))

    # Similarité cosinus
    sim = cosine_similarity([emb_ref], [emb_hyp])[0][0]

    scores.append({
        "question": r["question"],
        "semantic_similarity": sim
    })

# --- Résumé ---
mean_sim = np.mean([s["semantic_similarity"] for s in scores])
print(f"Moyenne de similarité sémantique : {mean_sim:.3f}")

# --- Export des scores détaillés ---
with open(OUT_FILE, "w", encoding="utf-8") as f:
    for s in scores:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"{len(scores)} réponses évaluées → {OUT_FILE}")