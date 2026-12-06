"""Compare regenerated CSV/JSON/TeX outputs with the archived copies in an `expected/` folder.

Numbers must agree to 1e-9 (relative); runtime fields in JSON summaries are ignored.
Usage: python tools/compare_outputs.py <out_dir> <expected_dir> [prefix of expected files to skip]
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

out, exp = Path(sys.argv[1]), Path(sys.argv[2])
skip = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
bad = 0
for e in sorted(exp.iterdir()):
    if skip and e.name.startswith(skip): print(f"SKIPPED  {e.name}"); continue
    o = out / e.name
    if not o.exists():
        print(f"MISSING  {e.name}"); bad += 1; continue
    if e.suffix == ".csv":
        a, b = pd.read_csv(o, keep_default_na=False), pd.read_csv(e, keep_default_na=False)
        ok = list(a.columns) == list(b.columns) and a.shape == b.shape
        if ok:
            for col in a.columns:
                x, y = pd.to_numeric(a[col], errors="coerce"), pd.to_numeric(b[col], errors="coerce")
                num_a, num_b = x.notna() | (a[col].astype(str).isin(["", "nan", "NaN"])), y.notna() | (b[col].astype(str).isin(["", "nan", "NaN"]))
                if num_a.all() and num_b.all() and (x.notna() | y.notna()).any():
                    ok &= bool(np.allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True))
                else:
                    ok &= a[col].astype(str).equals(b[col].astype(str))
    elif e.suffix == ".json":
        strip = lambda d: {k: v for k, v in d.items() if "runtime" not in k}
        ok = strip(json.load(open(o))) == strip(json.load(open(e)))
    else:
        ok = o.read_text() == e.read_text()
    print(("OK       " if ok else "DIFFERS  ") + e.name); bad += (not ok)
print(f"{bad} problem(s)"); sys.exit(1 if bad else 0)
