"""Command line: dcboot compare predictions.csv --a MODEL_A --b MODEL_B [--y Y] [--drug DRUG] [--cell CELL] [--B 2000] [--seed 0] [--ci t]
               dcboot power predictions.csv --a ... --b ... --grid 21,42,84,215"""
import argparse, json
import pandas as pd
from . import compare, power_grid, variance_decomposition, __version__

def main(argv=None):
    ap = argparse.ArgumentParser(prog="dcboot", description=f"dcboot {__version__}")
    ap.add_argument("command", choices=["compare", "power"]); ap.add_argument("csv")
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--y", default="y"); ap.add_argument("--drug", default="drug"); ap.add_argument("--cell", default="cell")
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ci", default="percentile", choices=["percentile", "t"]); ap.add_argument("--grid", default="21,42,84,215")
    a = ap.parse_args(argv); d = pd.read_csv(a.csv)
    args = (d[a.y], d[a.a], d[a.b], d[a.drug], d[a.cell])
    if a.command == "compare":
        out = compare(*args, B=a.B, seed=a.seed, ci=a.ci); out.update(variance_decomposition(*args, B=min(a.B, 1000), seed=a.seed))
        print(json.dumps(out, indent=2))
    else:
        print(power_grid(*args, [int(x) for x in a.grid.split(",")], B=min(a.B, 1000), seed=a.seed).to_string(index=False))

if __name__ == "__main__":
    main()
