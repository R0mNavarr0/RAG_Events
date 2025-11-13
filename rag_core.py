import os, re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBED_MODEL = os.getenv("EMBED_MODEL")
TZ = ZoneInfo("Europe/Paris")

MONTHS_FR = {
    "janvier":1,"février":2,"fevrier":2,"mars":3,"avril":4,"mai":5,"juin":6,"juillet":7,
    "août":8,"aout":8,"septembre":9,"octobre":10,"novembre":11,"décembre":12,"decembre":12
}

_emb = _vs = _retriever = _llm = None

def init_rag(k: int = 10):
    """
    Initialise (une fois) les composants RAG : embeddings, vectorstore,
    retriever et modèle de chat Mistral.

    Utilise un schéma lazy singleton :
    - MistralAIEmbeddings pour les embeddings,
    - FAISS.load_local pour le vectorstore,
    - as_retriever avec MMR pour le retriever,
    - ChatMistralAI pour le LLM.

    Args:
        k (int): Nombre de documents retournés par le retriever (top-k).

    Returns:
        tuple: (retriever, llm)
            retriever: objet LangChain compatible .invoke(query)
            llm: instance de ChatMistralAI prête à être invoquée
    """
    global _emb, _vs, _retriever, _llm
    if _emb is None:
        _emb = MistralAIEmbeddings(model=EMBED_MODEL, api_key=MISTRAL_API_KEY)
    if _vs is None:
        _vs = FAISS.load_local(VECTORSTORE_DIR, _emb, allow_dangerous_deserialization=True)
    if _retriever is None:
        _retriever = _vs.as_retriever(search_kwargs={"k": k, "fetch_k":40})
        _retriever.search_type = "mmr"
        _retriever.search_kwargs.update({"lambda_mult" : 0.5})
    if _llm is None:
        _llm = ChatMistralAI(model=CHAT_MODEL, api_key=MISTRAL_API_KEY, temperature=0.2)
    return _retriever, _llm

def now_paris():
    """
    Renvoie la date/heure actuelle en timezone Europe/Paris.

    Returns:
        datetime: Date/heure courante aware (Europe/Paris).
    """
    return datetime.now(TZ)

def weekend_range(now):
    """
    Calcule la fenêtre temporelle du prochain week-end
    (samedi et dimanche) à partir d'une date de référence.

    Args:
        now (datetime): Date/heure de référence (aware).

    Returns:
        tuple[datetime, datetime]: (début, fin) du week-end en timezone Paris.
    """
    wd = now.weekday()
    sat = now.date() + timedelta(days=(5 - wd) % 7)
    sun = sat + timedelta(days=1)
    return (datetime.combine(sat, datetime.min.time(), TZ),
            datetime.combine(sun, datetime.max.time(), TZ))

def last_weekend_range(now):
    """
    Calcule la fenêtre temporelle du week-end précédent
    (samedi et dimanche) à partir d'une date de référence.

    Args:
        now (datetime): Date/heure de référence (aware).

    Returns:
        tuple[datetime, datetime]: (début, fin) du week-end dernier en timezone Paris.
    """
    wd = now.weekday()
    sat = now.date() - timedelta(days=((wd - 5) % 7 or 7))
    sun = sat + timedelta(days=1)
    return (datetime.combine(sat, datetime.min.time(), TZ),
            datetime.combine(sun, datetime.max.time(), TZ))

def week_range_from_monday(monday_date):
    """
    Construit une fenêtre temporelle couvrant une semaine complète
    (lundi → dimanche), à partir d'une date de lundi.

    Args:
        monday_date (date): Date correspondant à un lundi.

    Returns:
        tuple[datetime, datetime]: (début, fin) de la semaine en timezone Paris.
    """
    start = datetime.combine(monday_date, datetime.min.time(), TZ)
    end   = datetime.combine(monday_date + timedelta(days=6), datetime.max.time(), TZ)
    return start, end

def month_range(year: int, month: int):
    """
    Construit une fenêtre temporelle couvrant un mois complet.

    Args:
        year (int): Année cible.
        month (int): Mois cible (1–12).

    Returns:
        tuple[datetime, datetime]: (début, fin) du mois en timezone Paris.
    """
    start = datetime(year, month, 1, 0, 0, 0, tzinfo=TZ)
    if month == 12:
        end = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=TZ) - timedelta(microseconds=1)
    else:
        end = datetime(year, month + 1, 1, 0, 0, 0, tzinfo=TZ) - timedelta(microseconds=1)
    return start, end

# Détection d'une année explicite (ex: "2025")
YEAR_RE = re.compile(r"\b(20\d{2})\b")

def extract_time_window(query: str, now: datetime):
    """
    Déduit une fenêtre temporelle (start, end) à partir d'une question en français.

    Gère plusieurs cas :
    - "aujourd'hui", "demain", "hier"
    - "ce week-end", "week-end dernier"
    - "semaine prochaine", "semaine dernière", "semaine passée", "semaine précédente"
    - "en septembre", "en novembre 2025", avec gestion des mentions
      "prochain/prochaine/suivant/suivante" ou "dernier/dernière/passé(e)".

    Args:
        query (str): Question utilisateur en langage naturel.
        now (datetime): Date/heure de référence (timezone Paris).

    Returns:
        tuple[datetime, datetime] | None:
            - Fenêtre temporelle (start, end) si une période est détectée.
            - None si aucune fenêtre explicite ne peut être extraite.
    """
    q = query.lower()

    if "aujourd'hui" in q or "aujourdhui" in q:
        d = now.date()
        return (datetime.combine(d, datetime.min.time(), TZ),
                datetime.combine(d, datetime.max.time(), TZ))
    if "demain" in q:
        d = now.date() + timedelta(days=1)
        return (datetime.combine(d, datetime.min.time(), TZ),
                datetime.combine(d, datetime.max.time(), TZ))
    if "hier" in q:
        d = now.date() - timedelta(days=1)
        return (datetime.combine(d, datetime.min.time(), TZ),
                datetime.combine(d, datetime.max.time(), TZ))

    if "week-end dernier" in q or "week end dernier" in q or "weekend dernier" in q:
        return last_weekend_range(now)
    if "ce week-end" in q or "ce weekend" in q or "ce week end" in q:
        return weekend_range(now)
    
    if "semaine prochaine" in q:
        wd = now.weekday()
        next_mon = now.date() + timedelta(days=(7 - wd))
        return week_range_from_monday(next_mon)
    if "semaine dernière" in q or "semaine passée" in q or "semaine précédente" in q:
        wd = now.weekday()
        last_mon = now.date() - timedelta(days=(wd + 7))
        return week_range_from_monday(last_mon)

    explicit_year = YEAR_RE.search(q)
    explicit_year = int(explicit_year.group(1)) if explicit_year else None

    is_next   = any(w in q for w in ["prochain", "prochaine", "suivant", "suivante"])
    is_last   = any(w in q for w in ["dernier", "dernière", "derniere", "précédent", "precedent", "passé", "passee", "passée"])

    for name, num in MONTHS_FR.items():
        if re.search(rf"\b{name}\b", q):
            if explicit_year:
                y = explicit_year
            else:
                y = now.year
                if is_next:
                    if num <= now.month:
                        y = now.year + 1
                elif is_last:
                    if num > now.month:
                        y = now.year - 1
            return month_range(y, num)

    return None

def filter_docs_by_time(docs, time_window):
    """
    Filtre une liste de documents en fonction d'une fenêtre temporelle
    sur leur métadonnée `start_datetime`.

    Les `start_datetime` sont supposées stockées en ISO 8601 UTC
    et sont converties en timezone Europe/Paris pour la comparaison.

    Args:
        docs (list[Document]): Liste de documents issus du retriever.
        time_window (tuple[datetime, datetime] | None): Fenêtre (start, end)
            en timezone Paris. Si None, aucun filtrage n'est appliqué.

    Returns:
        list[Document]: Sous-liste de documents dont la date de début
        est comprise dans la fenêtre.
    """
    if not time_window: return docs
    start_paris, end_paris = time_window
    kept = []
    for d in docs:
        s = d.metadata.get("start_datetime")
        if not s: continue
        dt_utc = pd.to_datetime(s, utc=True, errors="coerce")
        if pd.isna(dt_utc): continue
        dt_paris = dt_utc.tz_convert("Europe/Paris")
        if start_paris <= dt_paris <= end_paris:
            kept.append(d)
    return kept

def build_context(docs):
    """
    Construit un bloc de texte à partir d'une liste de documents,
    destiné à être injecté dans le prompt du LLM.

    Chaque document est formaté avec :
    - UID
    - Titre / Lieu
    - Adresse complète
    - Date de début
    - Texte (contenu du chunk)
    - URL

    Les blocs sont séparés par une ligne `---`.

    Args:
        docs (list[Document]): Documents pertinents retournés par FAISS.

    Returns:
        str: Contexte textuel concaténé.
    """
    blocks = []
    for d in docs:
        m = d.metadata
        blocks.append(
            f"UID {m.get('uid')}\n"
            f"Titre/Lieu: {m.get('venue')} ({m.get('address')}, "
            f"{m.get('postalcode')} {m.get('city')})\n"
            f"Début: {m.get('start_datetime')}\n"
            f"Texte:\n{d.page_content}\n"
            f"URL: {m.get('url')}"
        )
    return "\n\n---\n\n".join(blocks)

def render_sources(docs):
    """
    Génère une représentation compacte des sources (documents)
    à afficher en complément de la réponse (ex: CLI).

    Args:
        docs (list[Document]): Documents retenus pour la réponse.

    Returns:
        str: Liste formatée des sources, une par ligne.
    """
    return "\n".join(
        f"- {d.metadata.get('venue')} — {d.metadata.get('start_datetime')} — {d.metadata.get('url')}"
        for d in docs
    )

def answer(query: str) -> str:
    """
    Point d'entrée principal du RAG : prend une question utilisateur
    en entrée et renvoie une réponse textuelle générée par le LLM,
    basée uniquement sur les événements indexés.

    Étapes :
    1. Initialisation du retriever et du LLM (lazy).
    2. Extraction de la fenêtre temporelle éventuelle depuis la question.
    3. Retrieval des documents FAISS les plus pertinents.
    4. Filtrage des documents selon la fenêtre temporelle.
    5. Fallback : si aucun résultat, nouvelle requête enrichie par Y-M.
    6. Construction du contexte textuel.
    7. Génération de la réponse via Mistral (ChatMistralAI).

    Contraintes côté prompt :
    - Utilisation stricte du contexte fourni.
    - Mention de la fenêtre temporelle.
    - Réponse en français, claire, concise, avec date/lieu/adresse/URL.

    Args:
        query (str): Question utilisateur en langage naturel.

    Returns:
        str: Réponse finale générée par le modèle Mistral.
    """
    retriever, llm = init_rag(k=10)
    now = now_paris()
    time_window = extract_time_window(query, now)

    docs = retriever.invoke(query)
    docs = filter_docs_by_time(docs, time_window)

    if not docs and time_window:
        ws, _ = time_window
        q_boost = f"{query} {ws.strftime('%Y-%m')}"
        docs2 = retriever.invoke(q_boost)
        docs = filter_docs_by_time(docs2, time_window)

    if not docs:
        if time_window:
            ws, we = time_window
            return (f"Aucun événement pour la fenêtre "
                    f"{ws.strftime('%Y-%m-%d %H:%M %Z')} → {we.strftime('%Y-%m-%d %H:%M %Z')}.")
        return "Aucun événement correspondant trouvé."

    context = build_context(docs)
    today_str = now.strftime("%Y-%m-%d (%Z)")
    if time_window:
        ws, we = time_window
        window_str = f"{ws.strftime('%Y-%m-%d %H:%M %Z')} → {we.strftime('%Y-%m-%d %H:%M %Z')}"
    else:
        window_str = "non spécifiée"

    prompt = f"""Tu es un assistant qui recommande des événements culturels à Lyon.
Aujourd'hui: {today_str}
Fenêtre demandée: {window_str}

Contraintes:
- Utilise UNIQUEMENT le contexte fourni.
- Si rien ne correspond à la fenêtre, dis-le.
- Réponds en français, clair et concis, avec date, lieu, adresse, URL.

CONTEXTE:
{context}

QUESTION:
{query}

Réponse:"""
    return llm.invoke(prompt).content