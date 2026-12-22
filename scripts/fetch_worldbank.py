"""Download World Bank WDI indicators (AUS/CAN/GBR/USA, 2019-2025) to data/raw/WB/wdi_raw.csv.
Then run:  python scripts/migrate_to_master_schema.py   (it reads this file).
Run from the project folder:  python scripts/fetch_worldbank.py"""
import csv, json, urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "WB" / "wdi_raw.csv"
CODES = ["NY.GDP.MKTP.KD.ZG", "FP.CPI.TOTL.ZG", "PA.NUS.FCRF", "SL.EMP.TOTL.SP.ZS", "NY.GDP.PCAP.CD",
         "SP.POP.TOTL", "SP.POP.1564.TO", "SP.POP.GROW", "NY.GDP.MKTP.CD", "NY.GDP.MKTP.KD",
         "SL.UEM.TOTL.ZS", "SL.UEM.1524.ZS", "SE.TER.ENRL"]
rows = []
for code in CODES:
    url = (f"https://api.worldbank.org/v2/country/AUS;CAN;GBR;USA/indicator/{code}"
           f"?format=json&date=2019:2025&per_page=1000")
    with urllib.request.urlopen(url, timeout=60) as r:
        payload = json.load(r)
    for d in payload[1] or []:
        rows.append([d["countryiso3code"], d["date"], code, d["indicator"]["value"], "" if d["value"] is None else d["value"]])
    print("fetched", code)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["country_code", "year", "indicator_code", "indicator_name_wb", "value"]); w.writerows(rows)
print("done:", OUT)
