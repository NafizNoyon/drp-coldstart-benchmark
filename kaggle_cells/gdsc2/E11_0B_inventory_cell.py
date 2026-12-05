# ==================================================================================================
# NAFIZ — E11-0B | INVENTORY OF THE CLASSICAL-BASELINE ARCHIVE (read-only, no labels, no models)
# ATTACH: same as E11-0 (nafiz-baseline-predictions must be attached)
# ==================================================================================================
import zipfile, io
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

INPUT = Path("/kaggle/input")
KEYS = ("23B", "CLASSICAL", "XGB", "RIDGE", "GLOBAL_MEAN", "BASELINE")
print("=" * 100); print("NAFIZ — E11-0B | CLASSICAL ARCHIVE INVENTORY"); print("=" * 100)

def show(label, cols, nrows):
    cu = [str(c) for c in cols]
    print(f"\n- {label}\n  rows {nrows} | {len(cu)} cols: {cu[:25]}{' ...' if len(cu) > 25 else ''}")

n = 0
for f in sorted(INPUT.rglob("*")):
    if not f.is_file() or not any(k in str(f).upper() for k in KEYS):
        continue
    suf = f.suffix.lower()
    try:
        if suf == ".csv":
            d = pd.read_csv(f, nrows=3); nr = sum(1 for _ in open(f, "rb")) - 1
            show(str(f).replace(str(INPUT), ""), d.columns, nr); n += 1
        elif suf == ".parquet":
            s = pq.read_schema(f); show(str(f).replace(str(INPUT), ""), s.names, pq.ParquetFile(f).metadata.num_rows); n += 1
        elif suf == ".zip":
            with zipfile.ZipFile(f) as z:
                names = z.namelist()
                print(f"\n= ZIP {f.name}: {len(names)} members")
                for m in names:
                    ms = Path(m).suffix.lower()
                    if ms == ".csv":
                        with z.open(m) as fh:
                            d = pd.read_csv(fh, nrows=3)
                        show(f"{f.name}::{m}", d.columns, "?"); n += 1
                    elif ms == ".parquet":
                        s = pq.read_schema(io.BytesIO(z.read(m))); show(f"{f.name}::{m}", s.names, "?"); n += 1
                    elif ms in (".json", ".txt", ".md", ".npz", ".pkl", ".joblib", ".json"):
                        print(f"  member {m}")
        elif suf in (".json", ".npz", ".pkl", ".joblib", ".ubj", ".txt"):
            print(f"\n- {str(f).replace(str(INPUT), '')} ({f.stat().st_size/1024:.0f} KB)")
    except Exception as e:
        print(f"\n- {f}: unreadable ({type(e).__name__})")
print("\n" + "=" * 100); print(f"TABLES LISTED: {n}"); print("=" * 100)
