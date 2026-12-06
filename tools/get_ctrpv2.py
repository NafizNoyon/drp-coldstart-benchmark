"""Download CTRPv2.csv (DrEval release, Zenodo 10.5281/zenodo.23159774, CTRPv2.zip, ~520 MB) into data_raw/ and print its path."""
import sys, zipfile, urllib.request
from pathlib import Path
raw = Path(__file__).resolve().parents[1] / "data_raw"; raw.mkdir(exist_ok=True)
csv = raw / "CTRPv2" / "CTRPv2.csv"
if not csv.exists():
    z = raw / "CTRPv2.zip"
    if not z.exists():
        print("downloading CTRPv2.zip from Zenodo (about 520 MB) ...", file=sys.stderr)
        urllib.request.urlretrieve("https://zenodo.org/records/23159774/files/CTRPv2.zip?download=1", z)
    with zipfile.ZipFile(z) as f: f.extract("CTRPv2/CTRPv2.csv", raw)
print(csv)
