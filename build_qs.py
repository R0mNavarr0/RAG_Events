import random, json, re
import pandas as pd
from babel.dates import format_date
from datetime import date

df = pd.read_parquet('./data/raw_events.parquet')
df["firstdate_begin"] = pd.to_datetime(df["firstdate_begin"], errors="coerce", utc=True) 
df["firstdate_end"] = pd.to_datetime(df["firstdate_end"], errors="coerce", utc=True)

df["jour"] = df["firstdate_begin"].dt.tz_convert("Europe/Paris").dt.date

jours = pd.Series(sorted(df["jour"].unique())).sample(min(5, df["jour"].nunique()), random_state=42)

CATEGORIES = {
    "concerts": ["concert", "musique", "dj", "chorale", "live"],
    "expositions": ["expo", "exposition", "galerie", "art"],
    "conférences": ["conférence", "conference", "colloque", "débat"]
}

AUDIENCES = {
    "enfants" : ["enfants", "jeune public", "petits"],
    "familles" : ["famille", "parents"],
    "étudiants" : ["étudiants", "jeunes"]
}

qs = []

for d in jours:
    sub = df[df["jour"] == d]
    if sub.empty:
        continue

    # prends jusqu’à 5 événements ce jour-là
    sample = sub.sample(min(5, len(sub)), random_state=42)

    # date en français
    date_fr = format_date(d, format="d MMMM y", locale="fr_FR")

    events = []
    for _, r in sample.iterrows():
        lieu = r.get("location_name") or r.get("location_address") or "Lieu non précisé"
        url = r.get("canonicalurl") or "Pas d'URL"
        events.append(f"{r['title_fr']} à {lieu} le {date_fr}, en savoir plus : {url}")

    qs.append({
        "question": f"Quels événements ont lieu le {date_fr} ?",
        "expected_answer": " ; ".join(events)
    })


for theme, keywords in CATEGORIES.items():
    mask = df["title_fr"].fillna("").str.lower().apply(
        lambda x: any(re.search(k, x) for k in keywords)
    ) | df["description_fr"].fillna("").str.lower().apply(
        lambda x: any(re.search(k, x) for k in keywords)
    )
    sub = df[mask]
    if sub.empty:
        continue

    sample = sub.sample(min(5, len(sub)), random_state=42)
    events = []
    for _, r in sample.iterrows():
        date = pd.to_datetime(r["firstdate_begin"]).date()
        date = format_date(date, format="d MMMM y", locale="fr_FR")
        lieu = r.get("location_name") or r.get("location_address") or "Lieu non précisé"
        url = r.get("canonicalurl") or "Pas d'URL"
        events.append(f"{r['title_fr']} à {lieu} le {date}, en savoir plus : {url}")

    qs.append({
        "question": f"Quels {theme} ont lieu à Lyon ?",
        "expected_answer": " ; ".join(events)
    })

for audience, keywords in AUDIENCES.items():
    mask = df["title_fr"].fillna("").str.lower().apply(
        lambda x: any(re.search(k, x) for k in keywords)
    ) | df["description_fr"].fillna("").str.lower().apply(
        lambda x: any(re.search(k, x) for k in keywords)
    )
    sub = df[mask]
    if sub.empty:
        continue

    sample = sub.sample(min(5, len(sub)), random_state=42)
    events = []
    for _, r in sample.iterrows():
        date = pd.to_datetime(r["firstdate_begin"]).date()
        date = format_date(date, format="d MMMM y", locale="fr_FR")
        lieu = r.get("location_name") or r.get("location_address") or "Lieu non précisé"
        url = r.get("canonicalurl") or "Pas d'URL"
        events.append(f"{r['title_fr']} à {lieu} le {date}, en savoir plus : {url}")

    qs.append({
        "question": f"Quels événéments pour les {audience} ont lieu à Lyon ?",
        "expected_answer": " ; ".join(events)
    })

# === Export JSONL ===
output_path = "./data/evaluation_dataset.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for q in qs:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")

print(f"{len(qs)} questions sauvegardées dans {output_path}")