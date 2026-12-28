# Prepared Persian SMS data (Zenodo PSSC v0.3)

This directory is derived from `dataset_audit/raw/zenodo_7832188/PSSCv0.3.sqlite3`
by `dataset_audit/prepare_persian.py`. The raw snapshot is not modified.

- Source: https://zenodo.org/records/7832188 (DOI 10.5281/zenodo.7832188)
- Raw rows: 4324 (ham 2193, spam 2131)
- Modelling rows: 4173 (ham 2143, spam 2030)
- Train / test: 3338 / 835 (grouped split; fold 0 test)
- Quarantined/excluded rows are listed row-by-row with reasons in `row_manifest.csv`.
- `modelling_rows.csv` columns: source_id, label, raw_text, model_text, group_id, split.
- `row_manifest.csv` covers all raw rows and records every decision.
- `preparation_summary.json` contains method metadata and counts.

**License/privacy warning:** the source dataset has no explicit license. Use this
derived data only for local academic work pending permission, and do not publish
or redistribute raw messages. The original raw files contain real SMS messages.

See [the illustrated article](../../docs/ARTICLE.md) for a simple explanation of
the project and [the audit report](../../dataset_audit/AUDIT_REPORT.md) for the
full source audit. These files, along with the derived CSV/JSON files in this
folder, are local-only and excluded by `.gitignore`.
