# Data

Datasets are **not** committed to git (licenses are research-only). This folder is where they live.

```
data/
├── raw/          # downloaded datasets, untouched
└── processed/    # aligned, resized, split datasets saved as Parquet/CSV + images
```

## Planned datasets

| Dataset | Pairs | Source | Access | Role |
|---|---|---|---|---|
| FS2K | 2,104 photo-sketch pairs, 3 sketch styles | https://github.com/DengPingFan/FS2K | public (Google Drive / Baidu) | training + style holdout |
| CUHK CUFS | 606 photo-sketch pairs | CUHK MMLab | research request form | cross-dataset test only |

Rules:

- **Never** train on CUFS if it is used as the cross-dataset test set.
- CUFS/CUFSF are for academic research only — do not redistribute them.
- Download scripts arrive in Phase 1; paths are managed by `src/sketch2photo/paths.py`.
