# dcboot

Drug- and cell-clustered (two-way) bootstrap for paired comparisons of drug response prediction models, with Holm correction,
minimum detectable differences and variance decomposition. Companion package of the manuscript *Drug sampling limits model
comparison in cold-start cancer drug response prediction* (Akondo et al., in preparation).

```bash
pip install ./dcboot            # from the repository root
dcboot compare predictions.csv --a modelA --b modelB --y y --drug drug --cell cell --ci t
dcboot power   predictions.csv --a modelA --b modelB --grid 21,42,84,215
```

```python
import dcboot as dc
r = dc.compare(y, pred_a, pred_b, drug_ids, cell_ids, B=2000, seed=0, ci="t")
grid = dc.power_grid(y, pred_a, pred_b, drug_ids, cell_ids, n_drugs=[21, 42, 84, 215])
```

Notes
- With about 21 drug clusters, percentile intervals were slightly too narrow in simulation (coverage 90–93%); the `t` interval
  (estimate ± t with n_drugs − 1 degrees of freedom × SE) gave 92–95%. Minimum detectable differences are then underestimates.
- `drug_share` describes test-set sampling only; it does not include variation between training seeds or splits.
- Values above the observed number of drugs in `power_grid` are projections (`projection = True`).

Changes: 0.2.0 adds `compare`, `compare_pooled` (joint resampling over replicate test sets that share drugs or cell lines), the
`t` interval and the `projection` flag; the 0.1.0 functions are unchanged. Licence: MIT.
