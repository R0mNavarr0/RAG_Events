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