"""Prepare data/raw: download (or open) the dataset archive and unpack ONLY the real images.
Usage:  python data/download_data.py --url <direct link to the archive>
        python data/download_data.py --zip <path to a local copy of the archive>
The archive must contain <CLASS>/real/*.jpg (HAM10000 layout). Synthetic folders are not unpacked."""
import argparse, json, urllib.request, zipfile
from pathlib import Path

DATA_URL = ""  # <- paste the link where you obtained the archive, then run without arguments
HERE = Path(__file__).resolve().parent
EXT = (".jpg", ".jpeg", ".png")

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=DATA_URL)
ap.add_argument("--zip")
a = ap.parse_args()
archive = Path(a.zip) if a.zip else HERE / "archive.zip"
if not a.zip:
    if not a.url:
        raise SystemExit("Give --url <link> or --zip <file> (see README, section Data).")
    print("Downloading", a.url)
    urllib.request.urlretrieve(a.url, archive)
with zipfile.ZipFile(archive) as zf:
    names = [n for n in zf.namelist() if "/real/" in n and n.lower().endswith(EXT)]
    if not names:
        raise SystemExit("No <CLASS>/real images found in the archive.")
    zf.extractall(HERE / "raw", names)
    other = sum(n.lower().endswith(EXT) for n in zf.namelist()) - len(names)
(HERE.parent / "results").mkdir(exist_ok=True)
json.dump({"real": len(names), "synthetic_skipped": other}, open(HERE.parent / "results" / "dataset_info.json", "w"))
print(f"Unpacked {len(names)} real images to data/raw ({other} synthetic images were skipped).")
print("Optional: put HAM10000_metadata.csv in data/ to split by lesion_id.")
