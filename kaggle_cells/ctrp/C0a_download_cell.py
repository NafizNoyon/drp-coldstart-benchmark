# ==================================================================================================
# NAFIZ — CTRP-C0a (v2) | DOWNLOAD DrEval CTRPv2 (Zenodo) WITH FALLBACKS + FILE INVENTORY (no response values read)
# INTERNET: ON | GPU: OFF
# ==================================================================================================
import hashlib, json, zipfile, time, subprocess, urllib.request
from pathlib import Path
import pandas as pd

WORK, INPUT = Path("/kaggle/working"), Path("/kaggle/input")
RAW = WORK / "NAFIZ_CTRP" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
OUT = WORK / "NAFIZ_CTRP" / "C0a"; OUT.mkdir(parents=True, exist_ok=True)
RECORD = "17600096"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def api_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r: return json.load(r)
print("=" * 100); print("NAFIZ — CTRP-C0a v2 | download + inventory (no response values read)"); print("=" * 100)

# 1. candidate download URLs: latest version via the Zenodo API, then the fixed record
cands = {"CTRPv2.zip": [], "meta.zip": []}
for rid in ("latest", RECORD):
    try:
        rec = api_json(f"https://zenodo.org/api/records/{RECORD}/versions/latest") if rid == "latest" else api_json(f"https://zenodo.org/api/records/{RECORD}")
        print(f"[api] {rid}: record {rec.get('id')} version {rec.get('metadata', {}).get('version')}")
        for f in rec.get("files", []):
            k = f.get("key")
            if k in cands:
                cands[k] += [f["links"].get("self"), f["links"].get("content")]
    except Exception as e:
        print(f"[api] {rid}: failed ({e})")
for k in cands:
    cands[k] += [f"https://zenodo.org/api/records/{RECORD}/files/{k}/content", f"https://zenodo.org/records/{RECORD}/files/{k}?download=1"]
    cands[k] = [u for i, u in enumerate(cands[k]) if u and u not in cands[k][:i]]

def fetch(name):
    zp = RAW / name
    local = sorted(INPUT.rglob(name))            # manual fallback: user-attached Kaggle dataset
    if local and zipfile.is_zipfile(local[0]):
        print(f"[local] using attached {local[0]}"); return local[0]
    if zp.exists() and zipfile.is_zipfile(zp): return zp
    for url in cands[name]:
        for tool in (["curl", "-L", "--fail", "-sS", "-A", UA, "-o", str(zp), url], ["wget", "-q", "-U", UA, "-O", str(zp), url]):
            t0 = time.time()
            r = subprocess.run(tool, capture_output=True, text=True)
            ok = zp.exists() and zipfile.is_zipfile(zp)
            print(f"[try] {tool[0]:4s} {url[:95]} -> {'OK' if ok else 'fail'} ({time.time()-t0:.0f}s) {r.stderr.strip()[:120]}")
            if ok: return zp
            zp.unlink(missing_ok=True)
    raise SystemExit(f"Could not download {name}. Use the manual route: download it in your browser from "
                     f"https://zenodo.org/records/{RECORD} and attach it as a Kaggle dataset, then rerun.")

inv = {"record": RECORD, "files": {}}
for name in ("CTRPv2.zip", "meta.zip"):
    zp = fetch(name)
    inv["files"][name] = {"bytes": zp.stat().st_size, "sha256": sha(zp), "path": str(zp)}
    print(f"\n[download] {name}: {zp.stat().st_size/1e6:.1f} MB  SHA256 {inv['files'][name]['sha256'][:16]}...")
    with zipfile.ZipFile(zp) as z:
        z.extractall(RAW / name.replace(".zip", ""))
        for n in z.namelist():
            print(f"    {n}  ({z.getinfo(n).file_size/1e6:.2f} MB)")

print("\n[columns] header + row count of every table (values are NOT read)")
cols = {}
for p in sorted(RAW.rglob("*")):
    if p.is_file() and p.suffix.lower() in (".csv", ".tsv", ".txt"):
        sep = "\t" if p.suffix.lower() in (".tsv", ".txt") else ","
        try: hdr = pd.read_csv(p, sep=sep, nrows=0).columns.tolist()
        except Exception as e: hdr = [f"<unreadable: {e}>"]
        with open(p, "rb") as f: n = sum(1 for _ in f) - 1
        rel = str(p.relative_to(RAW)); cols[rel] = {"n_rows": n, "columns": hdr}
        print(f"\n  {rel}  rows={n:,}\n    columns: {hdr[:40]}{' ...' if len(hdr) > 40 else ''}")
inv["tables"] = cols
(OUT / "C0a_INVENTORY.json").write_text(json.dumps(inv, indent=2))
print("\nSaved", OUT / "C0a_INVENTORY.json")