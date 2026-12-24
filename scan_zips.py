import os
import io
import gzip
import requests
import pandas as pd
from datetime import datetime, timezone

# ---- Config ----
SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
BATCHDATA_API_KEY = os.environ.get("BATCHDATA_API_KEY", "").strip()

REDFIN_URL = (
    "https://redfin-public-data.s3.us-west-2.amazonaws.com/"
    "redfin_market_tracker/zip_code_market_tracker.tsv000.gz"
)
# Zillow Research public CSVs (free, updated monthly)
ZILLOW_ZHVI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)
ZILLOW_ZORI_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zori/"
    "Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"
)

RESTRICTED_STATES = {"IL", "OK", "SC"}
MIN_HOMES_SOLD = 15
MIN_PRICE = 65_000
MAX_PRICE = 260_000

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}


def fetch_redfin():
    print("Downloading Redfin ZIP tracker...")
    r = requests.get(REDFIN_URL, headers=BROWSER_HEADERS, timeout=180)
    r.raise_for_status()
    with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
        df = pd.read_csv(gz, sep="\t", low_memory=False)

    df.columns = [c.lower() for c in df.columns]
    df = df[df["property_type"] == "Single Family Residential"].copy()
    latest_date = df["period_end"].max()
    df = df[df["period_end"] == latest_date].copy()

    # Extract 5-digit ZIP from region column ("Zip Code: 44105")
    df["zip_code"] = (
        df["region"].astype(str).str.extract(r"(\d{5})")[0].fillna("")
    )
    df = df[df["zip_code"].str.len() == 5].copy()
    df = df[~df["state_code"].isin(RESTRICTED_STATES)].copy()

    for col in [
        "homes_sold",
        "median_sale_price",
        "median_dom",
        "price_drops",
        "inventory",
    ]:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    df = df[
        (df["homes_sold"] >= MIN_HOMES_SOLD)
        & (df["median_sale_price"] >= MIN_PRICE)
        & (df["median_sale_price"] <= MAX_PRICE)
        & df["median_dom"].notna()
        & df["price_drops"].notna()
    ].copy()

    df["price_drop_pct"] = (df["price_drops"] * 100.0).round(2)
    print(f"Redfin filtered rows ({latest_date}): {len(df)}")
    return df


def fetch_zillow_latest(url, value_col, yoy_col=None):
    print(f"Downloading Zillow CSV: {value_col}...")
    try:
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=90)
        r.raise_for_status()
        zdf = pd.read_csv(io.StringIO(r.text), low_memory=False)
        zdf["zip_code"] = zdf["RegionName"].astype(str).str.zfill(5)
        date_cols = [c for c in zdf.columns if c[:4].isdigit() and "-" in c]
        date_cols.sort()
        latest_col = date_cols[-1]
        out = pd.DataFrame({
            "zip_code": zdf["zip_code"],
            value_col: pd.to_numeric(zdf[latest_col], errors="coerce"),
        })
        if yoy_col and len(date_cols) >= 13:
            prev_col = date_cols[-13]
            prev = pd.to_numeric(zdf[prev_col], errors="coerce")
            out[yoy_col] = ((out[value_col] - prev) / prev * 100.0).round(2)
        return out.drop_duplicates(subset=["zip_code"])
    except Exception as e:
        print(f"Warning: Zillow fetch failed for {value_col}: {e}")
        return pd.DataFrame(columns=["zip_code", value_col])


def fetch_batchdata_distress(zip_code):
    """Optional Layer 2: Queries BatchData for distressed/motivated counts."""
    if not BATCHDATA_API_KEY:
        return None
    try:
        url = "https://api.batchdata.com/api/v1/property/search"
        headers = {
            "Authorization": f"Bearer {BATCHDATA_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "searchCriteria": {
                "query": zip_code,
                "quickLists": ["preforeclosure", "tax-delinquent", "vacant"],
            },
            "options": {"take": 1, "skip": 0},
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            return int(data.get("results", {}).get("meta", {}).get("results", 0))
    except Exception as e:
        print(f"BatchData lookup skipped for {zip_code}: {e}")
    return None


def norm(series, invert=False):
    s = pd.to_numeric(series, errors="coerce").fillna(series.median())
    rng = s.max() - s.min()
    if rng == 0 or pd.isna(rng):
        return pd.Series(0.5, index=s.index)
    n = (s - s.min()) / rng
    return (1.0 - n) if invert else n


def main():
    df = fetch_redfin()
    if df.empty:
        raise RuntimeError("No ZIP codes passed Redfin filters.")

    zhvi = fetch_zillow_latest(ZILLOW_ZHVI_URL, "zillow_zhvi", "zillow_yoy_pct")
    zori = fetch_zillow_latest(ZILLOW_ZORI_URL, "zillow_zori")

    df = df.merge(zhvi, on="zip_code", how="left")
    df = df.merge(zori, on="zip_code", how="left")

    # Rent-to-price annual gross yield (%)
    df["rent_to_price_pct"] = (
        (df["zillow_zori"] * 12.0) / df["median_sale_price"] * 100.0
    ).round(2)

    # Layer 1: Redfin (55%) + Zillow (45%)
    redfin_score = (
        0.40 * norm(df["price_drop_pct"])
        + 0.25 * norm(df["median_dom"], invert=True)
        + 0.20 * norm(df["homes_sold"])
        + 0.15 * norm(df["median_sale_price"], invert=True)
    )
    zillow_score = (
        0.60 * norm(df["rent_to_price_pct"].fillna(df["rent_to_price_pct"].median()))
        + 0.40 * norm(df["zillow_yoy_pct"].fillna(0), invert=True)
    )

    df["base_score"] = (0.55 * redfin_score + 0.45 * zillow_score) * 100.0
    df = df.sort_values("base_score", ascending=False).reset_index(drop=True)

    # Optional Layer 2: Check top 10 ZIPs for county distress counts if API key is set
    data_sources = "Redfin + Zillow Research"
    df["distress_count"] = None
    if BATCHDATA_API_KEY:
        data_sources = "Redfin + Zillow Research + County Distress (BatchData)"
        top = df.head(10).copy()
        top["distress_count"] = top["zip_code"].apply(fetch_batchdata_distress)
        if top["distress_count"].notna().any():
            top["deal_score"] = (
                0.65 * top["base_score"]
                + 0.35 * (norm(top["distress_count"].fillna(0)) * 100.0)
            ).round().astype(int)
            top = top.sort_values("deal_score", ascending=False)
            winner = top.iloc[0]
        else:
            winner = df.iloc[0].copy()
            winner["deal_score"] = int(round(winner["base_score"]))
    else:
        winner = df.iloc[0].copy()
        winner["deal_score"] = int(round(winner["base_score"]))

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    why_parts = [
        f"Ranked #1 out of {len(df):,} active US ZIP codes for {today_str} ({data_sources}).",
        f"Price drops: {winner['price_drop_pct']}% | DOM: {int(winner['median_dom'])}d | Sold: {int(winner['homes_sold'])}.",
    ]
    if pd.notna(winner.get("rent_to_price_pct")):
        why_parts.append(
            f"Zillow gross rent-to-price yield: {winner['rent_to_price_pct']}%."
        )
    if pd.notna(winner.get("zillow_yoy_pct")):
        why_parts.append(f"Zillow YoY value shift: {winner['zillow_yoy_pct']}%.")
    if pd.notna(winner.get("distress_count")):
        why_parts.append(
            f"County distress count (pre-foreclosure/tax/vacant): {int(winner['distress_count'])}."
        )

    payload = {
        "scan_date": today_str,
        "zip_code": str(winner["zip_code"]),
        "city": str(winner.get("city", winner.get("parent_metro_region", "Unknown"))).strip(),
        "state": str(winner["state_code"]).strip(),
        "region": str(winner.get("parent_metro_region", "")),
        "deal_score": int(winner["deal_score"]),
        "median_sale_price": int(round(winner["median_sale_price"])),
        "median_dom": int(round(winner["median_dom"])),
        "price_drop_pct": float(winner["price_drop_pct"]),
        "inventory": int(winner["inventory"]) if pd.notna(winner.get("inventory")) else None,
        "zillow_zhvi": int(round(winner["zillow_zhvi"])) if pd.notna(winner.get("zillow_zhvi")) else None,
        "zillow_zori": int(round(winner["zillow_zori"])) if pd.notna(winner.get("zillow_zori")) else None,
        "rent_to_price_pct": float(winner["rent_to_price_pct"]) if pd.notna(winner.get("rent_to_price_pct")) else None,
        "zillow_yoy_pct": float(winner["zillow_yoy_pct"]) if pd.notna(winner.get("zillow_yoy_pct")) else None,
        "distress_count": int(winner["distress_count"]) if pd.notna(winner.get("distress_count")) else None,
        "data_sources": data_sources,
        "why_chosen": " ".join(why_parts),
    }

    upsert_url = f"{SUPABASE_URL}/rest/v1/daily_zip_picks?on_conflict=scan_date"
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=representation",
    }
    resp = requests.post(upsert_url, json=payload, headers=headers, timeout=30)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Supabase upsert failed ({resp.status_code}): {resp.text}")
    print("Successfully saved #1 pick:", payload["zip_code"], payload["city"], payload["state"])


if __name__ == "__main__":
    main()
