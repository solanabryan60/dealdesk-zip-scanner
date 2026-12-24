import os, io, gzip, math, requests
import pandas as pd
from datetime import datetime, timezone

SUPABASE_URL = os.environ["SUPABASE_URL"].strip().rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
BATCHDATA_KEY = os.environ.get("BATCHDATA_API_KEY", "").strip()

REDFIN_URL = "https://redfin-public-data.s3.us-west-2.amazonaws.com/redfin_market_tracker/zip_code_market_tracker.tsv000.gz"
ZHVI_URL = "https://files.zillowstatic.com/research/public_csvs/zhvi/Zip_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
ZORI_URL = "https://files.zillowstatic.com/research/public_csvs/zori/Zip_zori_uc_sfrcondomfr_sm_sa_month.csv"
HDR = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}
EXCL = {"IL", "OK", "SC"}

def si(v):
    try:
        return None if v is None or pd.isna(v) or not math.isfinite(float(v)) else int(round(float(v)))
    except Exception:
        return None

def sf(v, d=2):
    try:
        return None if v is None or pd.isna(v) or not math.isfinite(float(v)) else round(float(v), d)
    except Exception:
        return None

def norm(s, inv=False):
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum() == 0:
        return pd.Series(0.5, index=s.index)
    x = x.fillna(x.median())
    rng = x.max() - x.min()
    if not rng or pd.isna(rng):
        return pd.Series(0.5, index=s.index)
    n = (x - x.min()) / rng
    return (1.0 - n) if inv else n

def get_zillow(url, col, yoy=None, meta=False):
    r = requests.get(url, headers=HDR, timeout=120)
    r.raise_for_status()
    z = pd.read_csv(io.StringIO(r.text), low_memory=False)
    z["zip_code"] = z["RegionName"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(5)
    dc = sorted([c for c in z.columns if len(c) >= 7 and c[:4].isdigit() and "-" in c])
    out = pd.DataFrame({"zip_code": z["zip_code"], col: pd.to_numeric(z[dc[-1]], errors="coerce")})
    if meta:
        out["city"] = z["City"].astype(str) if "City" in z.columns else "Unknown"
        out["state_code"] = z["State"].astype(str).str.upper() if "State" in z.columns else ""
        out["region"] = z["Metro"].astype(str) if "Metro" in z.columns else ""
    if yoy and len(dc) >= 13:
        prev = pd.to_numeric(z[dc[-13]], errors="coerce")
        out[yoy] = ((out[col] - prev) / prev.where(prev > 0) * 100.0).round(2)
    return out.drop_duplicates("zip_code")

def get_redfin():
    try:
        r = requests.get(REDFIN_URL, headers=HDR, timeout=180)
        if r.status_code != 200:
            print(f"Redfin HTTP {r.status_code}, using Zillow.")
            return pd.DataFrame()
        with gzip.GzipFile(fileobj=io.BytesIO(r.content)) as gz:
            df = pd.read_csv(gz, sep="\t", low_memory=False)
        df.columns = [str(c).lower() for c in df.columns]
        df = df[df["property_type"] == "Single Family Residential"]
        df = df[df["period_end"] == df["period_end"].max()].copy()
        df["zip_code"] = df["region"].astype(str).str.extract(r"(\d{5})")[0].fillna("")
        df = df[(df["zip_code"].str.len() == 5) & (~df["state_code"].astype(str).str.upper().isin(EXCL))]
        for c in ["homes_sold", "median_sale_price", "median_dom", "price_drops", "inventory"]:
            df[c] = pd.to_numeric(df.get(c), errors="coerce")
        df = df[(df["homes_sold"] >= 15) & (df["median_sale_price"].between(65000, 260000)) & df["median_dom"].notna() & df["price_drops"].notna()].copy()
        df["price_drop_pct"] = (df["price_drops"] * 100.0).round(2)
        return df.drop_duplicates("zip_code")
    except Exception as e:
        print("Redfin skipped:", e)
        return pd.DataFrame()

def get_distress(z):
    if not BATCHDATA_KEY:
        return None
    try:
        r = requests.post(
            "https://api.batchdata.com/api/v1/property/search",
            headers={"Authorization": f"Bearer {BATCHDATA_KEY}", "Content-Type": "application/json"},
            json={"searchCriteria": {"query": z, "quickLists": ["preforeclosure", "tax-delinquent", "vacant"]}, "options": {"take": 1}},
            timeout=20,
        )
        return si(r.json().get("results", {}).get("meta", {}).get("results")) if r.status_code == 200 else None
    except Exception:
        return None

def save(payload):
    url = f"{SUPABASE_URL}/rest/v1/daily_zip_picks?on_conflict=scan_date"
    h = {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {SUPABASE_KEY}", "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates,return=representation"}
    r = requests.post(url, json=payload, headers=h, timeout=30)
    if r.status_code not in (200, 201) and r.status_code == 400:
        keep = {"scan_date", "zip_code", "city", "state", "region", "deal_score", "median_sale_price", "median_dom", "price_drop_pct", "inventory", "why_chosen"}
        r = requests.post(url, json={k: v for k, v in payload.items() if k in keep}, headers=h, timeout=30)
    if r.status_code not in (200, 201):
        raise RuntimeError(f"Supabase error {r.status_code}: {r.text}")

def main():
    rf = get_redfin()
    zhvi = get_zillow(ZHVI_URL, "zillow_zhvi", "zillow_yoy_pct", meta=True)
    zori = get_zillow(ZORI_URL, "zillow_zori")

    if not rf.empty:
        df = rf.merge(zhvi[["zip_code", "zillow_zhvi", "zillow_yoy_pct"]], on="zip_code", how="left").merge(zori, on="zip_code", how="left")
        df["rent_to_price_pct"] = ((df["zillow_zori"] * 12.0) / df["median_sale_price"] * 100.0).round(2)
        s_rf = 0.40 * norm(df["price_drop_pct"]) + 0.25 * norm(df["median_dom"], True) + 0.20 * norm(df["homes_sold"]) + 0.15 * norm(df["median_sale_price"], True)
        s_zl = 0.60 * norm(df["rent_to_price_pct"]) + 0.40 * norm(df["zillow_yoy_pct"], True)
        df["base_score"] = (0.55 * s_rf + 0.45 * s_zl) * 100.0
        src = "Redfin + Zillow Research"
    else:
        df = zhvi.merge(zori, on="zip_code", how="inner")
        df = df[(~df["state_code"].isin(EXCL)) & df["zillow_zhvi"].between(65000, 260000) & (df["zillow_zori"] > 0)].copy()
        df["median_sale_price"], df["median_dom"], df["price_drop_pct"], df["inventory"], df["homes_sold"] = df["zillow_zhvi"], None, None, None, None
        df["rent_to_price_pct"] = ((df["zillow_zori"] * 12.0) / df["zillow_zhvi"] * 100.0).round(2)
        df["base_score"] = (0.55 * norm(df["rent_to_price_pct"]) + 0.30 * norm(df["zillow_yoy_pct"], True) + 0.15 * norm(df["zillow_zhvi"], True)) * 100.0
        src = "Zillow Research"

    df = df.sort_values("base_score", ascending=False).reset_index(drop=True)
    df["distress_count"] = None
    if BATCHDATA_KEY:
        src += " + County Distress"
        top = df.head(10).copy()
        top["distress_count"] = top["zip_code"].apply(get_distress)
        if top["distress_count"].notna().any():
            top["deal_score"] = (0.65 * top["base_score"] + 0.35 * norm(top["distress_count"]) * 100.0).round()
            w = top.sort_values("deal_score", ascending=False).iloc[0]
        else:
            w = df.iloc[0].copy(); w["deal_score"] = round(w["base_score"])
    else:
        w = df.iloc[0].copy(); w["deal_score"] = round(w["base_score"])

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    why = f"Ranked #1 out of {len(df):,} active US ZIP codes for {today} ({src})."
    if sf(w.get("rent_to_price_pct")) is not None:
        why += f" Rent-to-price yield: {sf(w['rent_to_price_pct'])}%."
    if sf(w.get("zillow_yoy_pct")) is not None:
        why += f" YoY value shift: {sf(w['zillow_yoy_pct'])}%."
    if si(w.get("distress_count")) is not None:
        why += f" County distress: {si(w['distress_count'])}."

    save({
        "scan_date": today, "zip_code": str(w["zip_code"]), "city": str(w.get("city", "Unknown")).strip(),
        "state": str(w["state_code"]).strip(), "region": str(w.get("region", "")).strip(),
        "deal_score": si(w["deal_score"]) or 0, "median_sale_price": si(w.get("median_sale_price")),
        "median_dom": si(w.get("median_dom")), "price_drop_pct": sf(w.get("price_drop_pct")),
        "inventory": si(w.get("inventory")), "zillow_zhvi": si(w.get("zillow_zhvi")),
        "zillow_zori": si(w.get("zillow_zori")), "rent_to_price_pct": sf(w.get("rent_to_price_pct")),
        "zillow_yoy_pct": sf(w.get("zillow_yoy_pct")), "distress_count": si(w.get("distress_count")),
        "data_sources": src, "why_chosen": why,
    })
    print("SUCCESS:", w["zip_code"], w.get("city"), w["state_code"])

if __name__ == "__main__":
    main()
