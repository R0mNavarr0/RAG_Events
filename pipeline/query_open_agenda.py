"""
Script de récupération des événements OpenAgenda pour la métropole de Lyon.

Ce module interroge l'API OpenDataSoft afin d'extraire les événements publics
du dataset « evenements-publics-openagenda », en appliquant les contraintes
suivantes :

    - Filtrage géographique : uniquement les événements dont le code INSEE
      correspond à Lyon (69123).
    - Filtrage temporel : uniquement les événements dont la date de début
      (firstdate_begin) est postérieure à un cutoff fixé à un an en arrière.
    - Récupération paginée : l'API étant limitée par un paramètre `limit`,
      les données sont collectées page par page.
    - Nettoyage minimal :
            * suppression des doublons sur plusieurs colonnes clés
            * suppression des colonnes avec plus de 50 % de valeurs manquantes

Fonctionnement :
----------------
1. Calcul d'un timestamp ISO représentant la limite temporelle (cutoff).
2. Appel initial (`select count(*)`) pour déterminer le nombre total d'événements
   correspondant au filtre.
3. Récupération des pages successives, chacune contenant jusqu'à `limit` entrées.
4. Construction d’un DataFrame pandas contenant l’ensemble des événements.
5. Application de filtres complémentaires (INSEE, cutoff).
6. Déduplication et suppression des colonnes trop incomplètes.
7. Export final sous forme de fichier Parquet dans `./data/raw_events.parquet`.

Usage :
-------
Ce script est utilisé en première étape du pipeline RAG afin de constituer une
base propre et récente d’événements culturels à Lyon. Il est typiquement exécuté
par `pipeline.py` ou manuellement pour rafraîchir les données sources.

Sortie :
--------
Le fichier :
    data/raw_events.parquet

Contient les événements bruts avant preprocessing et vectorisation.

Dépendances :
-------------
- requests (HTTP)
- pandas (manipulation de données)
- pyarrow / fastparquet (pour la sérialisation parquet)
- math (calcul du nombre de pages)

"""

import os, json, requests, pandas as pd, math

BASE_URL = "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records"

cutoff_ts = pd.Timestamp.utcnow() - pd.Timedelta(days=365)
cutoff_iso = cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

WHERE = f"location_insee = '69123' AND firstdate_begin >= '{cutoff_iso}'"

def fetch_all(limit=100):
    r = requests.get(
        BASE_URL,
        params={"select": "count(*) as n", "where": WHERE},
        timeout=30,
    )
    r.raise_for_status()
    n = int(r.json()["results"][0]["n"])
    if n == 0:
        return []

    pages = math.ceil(n / limit)
    out = []
    for i in range(pages):
        params = {
            "where": WHERE,
            "order_by": "-firstdate_begin",
            "limit": limit,
            "offset": i * limit,
        }
        r = requests.get(BASE_URL, params=params, timeout=30)
        r.raise_for_status()
        out.extend(r.json().get("results", []))
    return out

records = fetch_all()
df = pd.DataFrame.from_records(records)

if not df.empty:
    df = df[df["location_insee"] == "69123"].copy()
    dt = pd.to_datetime(df["firstdate_begin"], errors="coerce", utc=True)
    df = df[dt >= cutoff_ts].reset_index(drop=True)

df = df.drop_duplicates(subset=['firstdate_begin','location_name','location_address','location_city','location_insee'])
df = df.loc[:, df.isnull().mean() <= 0.5]

df.to_parquet("./data/raw_events.parquet", index=False)
print("ok -> data/raw_events.parquet")