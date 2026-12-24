import os
import io
import gzip
import math
import requests
import pandas as pd
from datetime import datetime, timezone

# ---- Config & Secret Validation ----
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
BATCHDATA_API_KEY = os.environ.get("BATCHDATA_API_KEY", "").strip()

if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError(
        "Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in GitHub Secrets."
    )

REDFIN_URL = (
    "https://redfin-public-data.s3.us-west-2.amazonaws.com/"
    "redfin_market_tracker/zip_code_market_tracker.tsv000.gz"
)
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


def safe_int(val):
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        if not math.isfinite(f):
            return None
        return int(round(f))
    except Exception:
        return None


def safe_float(val, digits=2):
    try:
        if val is None or pd.isna(val):
            return None
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def safe_str(val, default=""):
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return s if s and s.lower() != "nan" else default


def norm(series, invert=False):
    s = pd.to_numeric(series, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(0.5, index=series.index)
    med = s.median()
    s = s.fillna(med if pd.notna(med) else 0.0)
    lo, hi = s.min(), s.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        return pd.Series(0.5, index=series.index)
    n = (s - lo) / (hi - lo)
    return (1.0 - n) if invert else n


def fetch_redfin():
    print("Downloading Redfin ZIP tracker...")
    try:
        r = requests.get(REDFIN_URL, headers=BROWSER_HEADERS, timeout=180)
        if r.status_code != 200:
            print(f"Redfin unavailable (HTTP {r.status_code}). Using Zillow Research.")
            return pd.DataFrame()
        with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
            df = pd.read_csv(gz, sep="\t", low_memory=False)
        df.columns = [str(c).lower() for c in df.columns]
        if "property_type" not in df.columns or "period_end" not in df.columns:
            print("Redfin schema unexpected. Using Zillow Research.")
            return pd.DataFrame()
        df = df[df["property_type"] == "Single Family Residential"].copy()
        latest_date = df["period_end"].max()
        df = df[df["period_end"] == latest_date].copy()
        df["zip_code"] = (
            df["region"].astype(str).str.extract(r"(\d{5})")[0].fillna("")
        )
        df = df[df["zip_code"].str.len() == 5].copy()
        df = df[~df["state_code"].astype(str).str.upper().isin(RESTRICTED_STATES)].copy()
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
        df = df.drop_duplicates(subset=["zip_code"])
        print(f"Redfin filtered rows ({latest_date}): {len(df)}")
        return df
    except Exception as e:
        print(f"Redfin fetch skipped: {e}")
        return pd.DataFrame()


def fetch_zillow_latest(url, value_col, yoy_col=None, include_meta=False):
    print(f"Downloading Zillow CSV: {value_col}...")
    r = requests.get(url, headers=BROWSER_HEADERS, timeout=120)
    r.raise_for_status()
    zdf = pd.read_csv(io.StringIO(r.text), low_memory=False)
    if "RegionName" not in zdf.columns:
        raise RuntimeError(f"Zillow CSV missing RegionName column for {value_col}.")
    zdf["zip_code"] = zdf["RegionName"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    date_cols = sorted([c for c in zdf.columns if len(c) >= 7 and c[:4].isdigit() and "-" in c])
    if not date_cols:
        raise RuntimeError(f"Zillow CSV missing date columns for {value_col}.")
    latest_col = date_cols[-1]
    out = pd.DataFrame({
        "zip_code": zdf["zip_code"],
        value_col: pd.to_numeric(zdf[latest_col], errors="coerce"),
    })
    if include_meta:
        out["city"] = zdf["City"].astype(str) if "City" in zdf.columns else "Unknown"
        out["state_code"] = zdf["State"].astype(str).str.upper() if "State" in zdf.columns else ""
        out["parent_metro_region"] = zdf["Metro"].astype(str) if "Metro" in zdf.columns else ""
    if yoy_col and len(date_cols) >= 13:
        prev_col = date_cols[-13]
        prev = pd.to_numeric(zdf[prev_col], errors="coerce")
        valid = prev.notna() & (prev > 0)
        yoy = pd.Series(float("nan"), index=out.index)
        yoy[valid] = ((out.loc[valid, value_col] - prev[valid]) / prev[valid]) * 100.0
        out[yoy_col] = yoy.round(2)
    return out.drop_duplicates(subset=["zip_code"])


def fetch_batchdata_distress(zip_code):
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
            return safe_int(data.get("results", {}).get("meta", {}).get("results"))
    except Exception as e:
        print(f"BatchData lookup skipped for {zip_code}: {e}")
    return None


def upsert_supabase(payload):
    upsert_url = f"{SUPABASE_URL}/rest/v1/daily_zip_picks?on_conflict=scan_date"
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=representation",
    }
    resp = requests.post(upsert_url, json=payload, headers=headers, timeout=30)
    if resp.status_code in (200, 201):
        return resp
    # Fallback: if the optional Zillow/distress columns haven't been added via SQL yet
    if resp.status_code == 400 and ("column" in resp.text.lower() or "pgrst204" in resp.text.lower()):
        print("Optional columns not found in Supabase yet; retrying with base columns only...")
        base_keys = {
            "scan_date",
            "zip_code",
            "city",
            "state",
            "region",
            "deal_score",
            "median_sale_price",
            "median_dom",
            "price_drop_pct",
            "inventory",
            "why_chosen",
        }
        base_payload = {k: v for k, v in payload.items() if k in base_keys}
        resp2 = requests.post(upsert_url, json=base_payload, headers=headers, timeout=30)
        if resp2.status_code in (200, 201):
            return resp2
        raise RuntimeError(f"Supabase base upsert failed ({resp2.status_code}): {resp2.text}")
    raise RuntimeError(f"Supabase upsert failed ({resp.status_code}): {resp.text}")


def main():
    redfin_df = fetch_redfin()
    zhvi = fetch_zillow_latest(ZILLOW_ZHVI_URL, "zillow_zhvi", "zillow_yoy_pct", include_meta=True)
    zori = fetch_zillow_latest(ZILLOW_ZORI_URL, "zillow_zori")

    if not redfin_df.empty:
        df = redfin_df.merge(
            zhvi[["zip_code", "zillow_zhvi", "zillow_yoy_pct"]],
            on="zip_code",
            how="left",
        )
        df = df.merge(zori, on="zip_code", how="left")
        df["rent_to_price_pct"] = (
            (df["zillow_zori"] * 12.0) / df["median_sale_price"] * 100.0
        ).round(2)
        redfin_score = (
            0.40 * norm(df["price_drop_pct"])
            + 0.25 * norm(df["median_dom"], invert=True)
            + 0.20 * norm(df["homes_sold"])
            + 0.15 * norm(df["median_sale_price"], invert=True)
        )
        zillow_score = (
            0.60 * norm(df["rent_to_price_pct"])
            + 0.40 * norm(df["zillow_yoy_pct"], invert=True)
        )
        df["base_score"] = (0.55 * redfin_score + 0.
