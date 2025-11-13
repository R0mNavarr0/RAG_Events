import os
import re
import json
import textwrap
import pandas as pd

INPUT_PARQUET = "./data/raw_events.parquet"
OUTPUT_JSONL = "./data/preprocessed_documents.jsonl"


def clean_text(x: str) -> str:
    """
    Nettoie un texte brut provenant d'OpenAgenda.

    Cette fonction :
    - remplace les balises HTML <br> par des retours à la ligne,
    - supprime toute autre balise HTML,
    - normalise les espaces multiples,
    - convertit None/NaN en chaîne vide.

    Args:
        x (str): Texte brut à nettoyer.

    Returns:
        str: Texte propre et normalisé.
    """
    if pd.isna(x):
        return ""
    out = (
        str(x)
        .replace("<br>", "\n")
        .replace("<br/>", "\n")
        .replace("<br />", "\n")
    )
    out = re.sub(r"<[^>]+>", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def to_iso(val):
    """
    Convertit une valeur datetime en chaîne ISO 8601.

    Si la valeur est :
    - NaN/None → renvoie None
    - un Timestamp pandas → conversion isoformat()
    - autre → conversion str(val)

    Args:
        val: Valeur à convertir (Timestamp, str ou None).

    Returns:
        str | None: Chaîne ISO 8601 ou None.
    """
    if pd.isna(val):
        return None
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return str(val)


def build_page_content(row: pd.Series) -> str:
    """
    Construit un texte descriptif final pour un événement,
    destiné à être utilisé comme `page_content` par le RAG.

    Le texte concatène :
    - titre
    - adresse complète
    - dates de début/fin
    - description longue ou courte

    Args:
        row (pd.Series): Ligne du DataFrame représentant un événement.

    Returns:
        str: Texte complet prêt pour la vectorisation.
    """
    title = clean_text(row.get("title_fr", ""))
    desc_short = clean_text(row.get("description_fr", ""))
    desc_long = clean_text(row.get("longdescription_fr", ""))

    when_start = row.get("firstdate_begin", "")
    when_end = row.get("firstdate_end", "")

    place_name = clean_text(row.get("location_name", ""))
    address = clean_text(row.get("location_address", ""))
    postcode = clean_text(row.get("location_postalcode", ""))
    city = clean_text(row.get("location_city", ""))

    full_addr = ", ".join([p for p in [place_name, address, postcode, city] if p])

    parts = [
        f"Titre: {title}" if title else "",
        f"Adresse: {full_addr}" if full_addr else "",
        f"Début: {when_start}" if when_start is not None and when_start != "" else "",
        f"Fin: {when_end}" if when_end is not None and when_end != "" else "",
        "Description:",
        desc_long if desc_long else desc_short,
    ]
    text = "\n".join([p for p in parts if p])
    text = textwrap.dedent(text).strip()
    return text


def df_to_documents(df_events: pd.DataFrame):
    """
    Convertit un DataFrame d'événements OpenAgenda
    en une liste de documents exploitables par un pipeline RAG.

    Chaque document contient :
    - un champ textuel `page_content`
    - un dictionnaire `metadata` pour l'indexation dans FAISS

    Args:
        df_events (pd.DataFrame): Données d'événements pré-nettoyées.

    Returns:
        list[dict]: Liste de documents structurés.
    """
    docs = []
    for _, row in df_events.iterrows():
        page_content = build_page_content(row)

        meta = {
            "uid": row.get("uid"),
            "title" : row.get("title_fr"),
            "city": row.get("location_city"),
            "insee": row.get("location_insee"),
            "address": row.get("location_address"),
            "postalcode": row.get("location_postalcode"),
            "venue": row.get("location_name"),
            "start_datetime": to_iso(row.get("firstdate_begin")),
            "end_datetime": to_iso(row.get("firstdate_end")),
            "url": row.get("canonicalurl"),
        }

        docs.append(
            {
                "page_content": page_content,
                "metadata": meta,
            }
        )
    return docs


def main():
    """
    Point d'entrée principal du script de préprocessing.

    Pipeline :
    1. Charge le fichier Parquet `raw_events.parquet`
    2. Convertit les colonnes de dates en Timestamps UTC
    3. Construit les documents textuels
    4. Exporte un fichier JSONL `preprocessed_documents.jsonl`
       qui servira de base à la vectorisation FAISS.

    Crée automatiquement le dossier `data/` si nécessaire.
    """
    os.makedirs("data", exist_ok=True)

    df = pd.read_parquet(INPUT_PARQUET)

    df["firstdate_begin"] = pd.to_datetime(df["firstdate_begin"], errors="coerce", utc=True)
    df["firstdate_end"] = pd.to_datetime(df["firstdate_end"], errors="coerce", utc=True)

    documents = df_to_documents(df)

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"ok -> {OUTPUT_JSONL} ({len(documents)} documents)")


if __name__ == "__main__":
    main()