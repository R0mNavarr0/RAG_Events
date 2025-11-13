# rag_core.py
import os, re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# --- Config ---
VECTORSTORE_DIR = os.getenv("VECTORSTORE_DIR")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBED_MODEL = os.getenv("EMBED_MODEL")
TZ = ZoneInfo("Europe/Paris")

MONTHS_FR = {
    "janvier":1,"février":2,"fevrier":2,"mars":3,"avril":4,"mai":5,"juin":6,"juillet":7,
    "août":8,"aout":8,"septembre":9,"octobre":10,"novembre":11,"décembre":12,"decembre":12
}

# --- Singleton lazy ---
_emb = _vs = _retriever = _llm = None

def init_rag(k: int = 50):
    """À appeler une fois au démarrage (CLI, API, évaluation)."""
    global _emb, _vs, _retriever, _llm
    if _emb is None:
        _emb = MistralAIEmbeddings(model=EMBED_MODEL, api_key=MISTRAL_API_KEY)
    if _vs is None:
        _vs = FAISS.load_local(VECTORSTORE_DIR, _emb, allow_dangerous_deserialization=True)
    if _retriever is None:
        _retriever = _vs.as_retriever(search_kwargs={"k": k, "fetch_k":200})
        _retriever.search_type = "mmr"
        _retriever.search_kwargs.update({"lambda_mult" : 0.5})
    if _llm is None:
        _llm = ChatMistralAI(model=CHAT_MODEL, api_key=MISTRAL_API_KEY, temperature=0.2)
    return _retriever, _llm

# --- Fenêtres temporelles ---
def now_paris(): return datetime.now(TZ)

def weekend_range(now):
    wd = now.weekday()  # 0=lun..6=dim
    sat = now.date() + timedelta(days=(5 - wd) % 7)
    sun = sat + timedelta(days=1)
    return (datetime.combine(sat, datetime.min.time(), TZ),
            datetime.combine(sun, datetime.max.time(), TZ))

def last_weekend_range(now):
    wd = now.weekday()
    sat = now.date() - timedelta(days=((wd - 5) % 7 or 7))  # samedi précédent
    sun = sat + timedelta(days=1)
    return (datetime.combine(sat, datetime.min.time(), TZ),
            datetime.combine(sun, datetime.max.time(), TZ))

def week_range_from_monday(monday_date):
    start = datetime.combine(monday_date, datetime.min.time(), TZ)
    end   = datetime.combine(monday_date + timedelta(days=6), datetime.max.time(), TZ)
    return start, end

def month_range(year: int, month: int):
    start = datetime(year, month, 1, 0, 0, 0, tzinfo=TZ)
    if month == 12:
        end = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=TZ) - timedelta(microseconds=1)
    else:
        end = datetime(year, month + 1, 1, 0, 0, 0, tzinfo=TZ) - timedelta(microseconds=1)
    return start, end

YEAR_RE = re.compile(r"\b(20\d{2})\b")  # capte 2000-2099

def extract_time_window(query: str, now: datetime):
    q = query.lower()

    # 1) expressions jour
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

    # 2) week-end
    if "week-end dernier" in q or "week end dernier" in q or "weekend dernier" in q:
        return last_weekend_range(now)
    if "ce week-end" in q or "ce weekend" in q or "ce week end" in q:
        return weekend_range(now)

    # 3) semaines
    if "semaine prochaine" in q:
        wd = now.weekday()
        next_mon = now.date() + timedelta(days=(7 - wd))
        return week_range_from_monday(next_mon)
    if "semaine dernière" in q or "semaine passée" in q or "semaine précédente" in q:
        wd = now.weekday()
        last_mon = now.date() - timedelta(days=(wd + 7))
        return week_range_from_monday(last_mon)

    # 4) mois explicites + modificateurs et/ou année explicite
    explicit_year = YEAR_RE.search(q)
    explicit_year = int(explicit_year.group(1)) if explicit_year else None

    is_next   = any(w in q for w in ["prochain", "prochaine", "suivant", "suivante"])
    is_last   = any(w in q for w in ["dernier", "dernière", "derniere", "précédent", "precedent", "passé", "passee", "passée"])

    for name, num in MONTHS_FR.items():
        if re.search(rf"\b{name}\b", q):
            if explicit_year:
                y = explicit_year
            else:
                # Par défaut on prend l'année courante,
                # même si le mois est passé. On ne décale que si l'utilisateur le demande.
                y = now.year
                if is_next:
                    # mois prochain (ex: "décembre prochain")
                    if num <= now.month:
                        y = now.year + 1
                elif is_last:
                    # mois dernier (ex: "octobre dernier")
                    if num > now.month:
                        y = now.year - 1
            return month_range(y, num)

    # 5) rien de détecté
    return None

def filter_docs_by_time(docs, time_window):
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
    return "\n".join(
        f"- {d.metadata.get('venue')} — {d.metadata.get('start_datetime')} — {d.metadata.get('url')}"
        for d in docs
    )

def answer(query: str) -> str:
    """Réponse texte finale pour réutilisation partout."""
    retriever, llm = init_rag(k=50)
    now = now_paris()
    time_window = extract_time_window(query, now)

    docs = retriever.invoke(query)
    docs = filter_docs_by_time(docs, time_window)

    # fallback léger si vide et fenêtre mensuelle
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