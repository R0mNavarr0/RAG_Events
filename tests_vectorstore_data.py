import os
from pathlib import Path
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR"))
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL")


def load_vectorstore():
    assert VECTORSTORE_DIR.exists(), (
        f"{VECTORSTORE_DIR} introuvable. Lance d'abord build_vectorstore.py"
    )
    emb = MistralAIEmbeddings(model=EMBED_MODEL, api_key=MISTRAL_API_KEY)
    vs = FAISS.load_local(
        str(VECTORSTORE_DIR),
        emb,
        allow_dangerous_deserialization=True,
    )
    return vs


def get_all_docs(vs: FAISS):
    """
    Récupère tous les Documents stockés dans FAISS.
    LangChain stocke les docs dans vs.docstore._dict (clé -> Document).
    """
    store = vs.docstore
    if hasattr(store, "_dict"):  # cas standard
        return list(store._dict.values())
    # fallback, au cas où l’implémentation change
    try:
        return list(store.search("dummy"))  # peu probable mais par sécurité
    except Exception:
        raise RuntimeError("Impossible de récupérer les documents du docstore.")


def test_all_events_are_in_lyon_and_insee_69123():
    vs = load_vectorstore()
    docs = get_all_docs(vs)
    assert docs, "Aucun document trouvé dans le vectorstore."

    cities = {d.metadata.get("city") for d in docs}
    insee_codes = {d.metadata.get("insee") for d in docs}

    # Tous les INSEE doivent être 69123
    assert insee_codes == {"69123"}, f"INSEE attendu '69123', trouvé {insee_codes}"

    # Toutes les villes doivent contenir 'Lyon'
    assert all(
        (c is not None) and ("lyon" in str(c).lower())
        for c in cities
    ), f"Certaines villes ne semblent pas être Lyon: {cities}"


def test_all_events_are_younger_than_one_year():
    vs = load_vectorstore()
    docs = get_all_docs(vs)
    assert docs, "Aucun document trouvé dans le vectorstore."

    # Récupérer toutes les start_datetime des métadonnées
    starts = [d.metadata.get("start_datetime") for d in docs]
    ts = pd.to_datetime(starts, errors="coerce", utc=True)

    # Toutes les dates doivent être parseables
    assert ts.notna().all(), (
        "Certaines start_datetime ne sont pas parseables en datetime.\n"
        f"Exemples bruts: {starts[:5]}"
    )

    cutoff = pd.Timestamp.utcnow() - pd.Timedelta(days=365)

    # Autorise une légère tolérance d'1 jour pour éviter les faux négatifs
    too_old = ts < (cutoff - pd.Timedelta(days=1))
    if too_old.any():
        oldest = ts.min()
        raise AssertionError(
            f"Des événements datent de plus d'un an : min={oldest}, cutoff={cutoff}"
        )