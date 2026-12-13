# ==============================================================================
# NAFIZ - P7 COLLECT DEEP-MODEL TRAINING HISTORIES (Review 1, Q1-012)
# Read-only search. No training, no split changes, no test labels read.
# Looks for TRAINING_HISTORY*.csv of GCNPath, DeepFusionCDR and HypergraphCDR
# in /kaggle/input (all attached datasets, also inside .zip files) and in
# /kaggle/working, and packs every copy found into one small zip with a manifest.
# ==============================================================================
import csv, hashlib, io, json, re, zipfile
from datetime import datetime, timezone
from pathlib import Path

SEARCH_ROOTS = [Path("/kaggle/input"), Path("/kaggle/working")]
OUT_DIR = Path("/kaggle/working/NAFIZ_P7_HISTORIES")
OUT_ZIP = Path("/kaggle/working/NAFIZ_P7_DEEP_HISTORIES.zip")
NAME_RE = re.compile(r"TRAINING_HISTORY.*\.csv$", re.I)
MODEL_KEYS = {
    "GCNPATH": re.compile(r"gcnpath|step23d1", re.I),
    "DEEPFUSIONCDR": re.compile(r"deepfusion|step23d2", re.I),
    "HYPERGRAPHCDR": re.compile(r"hypergraph|hypercdr|step23d3", re.I),
    "PPG_DRN": re.compile(r"ppg", re.I),
}
SPLIT_RE = re.compile(r"(STRICT_DOUBLE_BLIND_R\d|SCAFFOLD_DRUG_BLIND_R\d|CELL_BLIND_R\d|STRICT_R\d|SCAFFOLD_R\d|CELL_R\d|\bR[1-5]\b)", re.I)
MAX_ZIP_BYTES = 2_000_000_000  # skip archives larger than 2 GB


def guess(path_text):
    model = next((m for m, rx in MODEL_KEYS.items() if rx.search(path_text)), "UNKNOWN")
    hits = SPLIT_RE.findall(path_text)
    return model, (hits[-1].upper() if hits else "UNKNOWN")


def describe(raw):
    text = raw.decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    header = rows[0] if rows else []
    return header, max(len(rows) - 1, 0)


found = []


def record(source, inner, raw):
    full = f"{source}::{inner}" if inner else str(source)
    model, split = guess(full)
    header, n = describe(raw)
    sha = hashlib.sha256(raw).hexdigest()
    found.append({"source": str(source), "inner_path": inner, "model_guess": model,
                  "split_guess": split, "rows": n, "columns": header,
                  "has_test_column": any("test" in c.lower() for c in header),
                  "sha256": sha, "bytes": len(raw)})
    return sha


OUT_DIR.mkdir(parents=True, exist_ok=True)
saved = {}
n_zip_checked = 0
for root in SEARCH_ROOTS:
    if not root.exists():
        continue
    for p in root.rglob("*"):
        if not p.is_file() or OUT_DIR in p.parents or p == OUT_ZIP:
            continue
        if NAME_RE.search(p.name):
            raw = p.read_bytes()
            sha = record(p, "", raw)
            saved.setdefault(sha, (str(p), raw))
        elif p.suffix.lower() == ".zip" and p.stat().st_size <= MAX_ZIP_BYTES:
            n_zip_checked += 1
            try:
                with zipfile.ZipFile(p) as z:
                    for info in z.infolist():
                        if NAME_RE.search(Path(info.filename).name):
                            raw = z.read(info)
                            sha = record(p, info.filename, raw)
                            saved.setdefault(sha, (f"{p}::{info.filename}", raw))
            except zipfile.BadZipFile:
                pass

# write unique files (deduplicated by SHA-256) and a manifest
manifest = []
for i, (sha, (where, raw)) in enumerate(sorted(saved.items(), key=lambda kv: kv[1][0])):
    model, split = guess(where)
    name = f"{i:03d}_{model}_{split}_{sha[:8]}.csv"
    (OUT_DIR / name).write_bytes(raw)
    manifest.append({"file": name, "first_seen_at": where, "sha256": sha})

meta = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "zips_checked": n_zip_checked, "copies_found": len(found),
        "unique_files": len(saved), "note": "read-only collection; no labels read"}
(OUT_DIR / "MANIFEST_FILES.json").write_text(json.dumps(manifest, indent=2))
(OUT_DIR / "ALL_COPIES_FOUND.json").write_text(json.dumps(found, indent=2))
(OUT_DIR / "RUN_INFO.json").write_text(json.dumps(meta, indent=2))

with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT_DIR.iterdir()):
        z.write(f, f"NAFIZ_P7_HISTORIES/{f.name}")

# summary
print(json.dumps(meta, indent=2))
summary = {}
for r in found:
    key = (r["model_guess"], r["split_guess"])
    summary.setdefault(key, set()).add((r["sha256"][:8], r["rows"]))
print("\nmodel / split -> unique files (sha8, epochs)")
for (m, s), v in sorted(summary.items()):
    print(f"  {m:14s} {s:24s} {sorted(v)}")
deep = {m for (m, _s) in summary if m in ("GCNPATH", "DEEPFUSIONCDR", "HYPERGRAPHCDR")}
print("\ndeep models with at least one history:", sorted(deep) or "NONE")
if any(r["has_test_column"] for r in found):
    print("NOTE: some history files have a column with 'test' in its name; they were only copied, not used.")
print(f"\nOutput: {OUT_ZIP} ({OUT_ZIP.stat().st_size/1e6:.2f} MB). Download this zip and send it.")
