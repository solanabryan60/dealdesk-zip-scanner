import os
import pandas as pd
import requests
from datetime import date

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

REDFIN_ZIP_URL = (
    "https://redfin-public-data.s3.us-west-2.amazonaws.com/"
    "redfin_market_tracker/zip_code_market_tracker.tsv000.gz"
)

# States with strict wholesale licensing restrictions to exclude
EXCLUDED_STATES = {"IL", "OK", "SC"}

def run_daily_scan():
    print("Downloading live Redfin nationwide ZIP dataset...")
    df = pd.read_csv(REDFIN_ZIP_URL, sep="\t", compression="gzip", low_memory=False)

    latest_date = df["period_end"].max()
    df = df[
        (df["period_end"] == latest_date)
        & (df["property_type"] == "Single Family Residential")
        & (~df["state_code"].isin(EXCLUDED_STATES))
    ].copy()

    df = df.dropna(subset=["median_sale_price", "median_dom", "price_drops", "homes_sold"])
    df = df[
        (df["homes_sold"] >= 15)
        & (df["median_sale_price"] >= 65000)
        & (df["median_sale_price"] <= 260000)
    ].copy()

    df["price_drop_pct"] = (df["price_drops"].clip(0, 1)) * 100
    df["score_drops"] = df["price_drops"].rank(pct=True) * 35
    df["score_dom"] = df["median_dom"].rank(pct=True) * 25
    df["score_volume"] = df["homes_sold"].rank(pct=True) * 25
    df["score_price"] = (1 - df["median_sale_price"].rank(pct=True)) * 15
    df["deal_score"] = (
        df["score_drops"] + df["score_dom"] + df["score_volume"] + df["score_price"]
    ).round().astype(int)

    top = df.sort_values("deal_score", ascending=False).iloc[0]

    zip_code = str(top["region"]).replace("Zip Code: ", "").strip().zfill(5)
    city = str(top["city"])
    state = str(top["state_code"])
    price = int(top["median_sale_price"])
    dom = int(top["median_dom"])
    drops = round(float(top["price_drop_pct"]), 1)
    sold = int(top["homes_sold"])

    why_chosen = (
        f"Ranked #1 out of {len(df):,} active US ZIP codes for {date.today().isoformat()}. "
        f"{drops}% of listings had price cuts (strong seller motivation), homes are averaging "
        f"{dom} days on market, median price sits at ${price:,} (sweet spot for cash buyers), "
        f"and {sold} homes closed recently proving active buyer liquidity."
    )

    payload = {
        "scan_date": date.today().isoformat(),
        "zip_code": zip_code,
        "city": city,
        "state": state,
        "deal_score": int(top["deal_score"]),
        "median_sale_price": price,
        "median_dom": dom,
        "price_drop_pct": drops,
        "inventory": int(top["inventory"]) if pd.notna(top["inventory"]) else 0,
        "why_chosen": why_chosen,
    }

    r = requests.post(
        f"{SUPABASE_URL}/rest/v1/daily_zip_picks",
        headers={
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        },
        json=payload,
        timeout=30,
    )
    r.raise_for_status()
    print(f"Saved #1 Daily Pick: {city}, {state} {zip_code} (Score: {payload['deal_score']}/100)")

if __name__ == "__main__":
    run_daily_scan()
