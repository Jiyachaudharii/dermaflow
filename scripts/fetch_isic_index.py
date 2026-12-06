"""Build data/isic_index.csv: one row per SIIM-ISIC 2020 training image with its ISIC Archive
lesion_id, image/thumbnail URLs, license and attribution. Metadata only: no images are downloaded.

    python scripts/fetch_isic_index.py
"""
import csv, time
from pathlib import Path
import httpx

OUT = Path(__file__).resolve().parent.parent / "data" / "isic_index.csv"
URL = "https://api.isic-archive.com/api/v2/images/search/?collections=70&limit=100"  # 70 = Challenge 2020: Training
FIELDS = ["image_id", "patient_id", "lesion_id", "thumbnail_url", "image_url", "license", "attribution"]

def main():
    rows, url = [], URL
    with httpx.Client(timeout=60, headers={"User-Agent": "dermaflow-research/0.1"}) as c:
        while url:
            for attempt in range(5):
                try:
                    r = c.get(url); r.raise_for_status(); d = r.json(); break
                except httpx.HTTPError:
                    time.sleep(2 ** attempt)
            else:
                raise SystemExit(f"failed: {url}")
            for x in d["results"]:
                cl = x["metadata"].get("clinical", {})
                rows.append({"image_id": x["isic_id"], "patient_id": cl.get("patient_id"),
                             "lesion_id": cl.get("lesion_id"),
                             "thumbnail_url": x["files"]["thumbnail_256"]["url"],
                             "image_url": x["files"]["full"]["url"],
                             "license": x["copyright_license"], "attribution": x.get("attribution")})
            url = d.get("next")
            if len(rows) % 5000 < 100:
                print(len(rows), "of", d["count"], flush=True)
            time.sleep(0.15)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
    print("wrote", len(rows), "rows to", OUT)

if __name__ == "__main__":
    main()
