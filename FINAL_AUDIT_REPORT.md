# Final Audit Report

**Project:** Persian SMS Spam Detection
**Review date:** 2026-12-28
**Scope:** Complete final quality review of source code, data preparation, machine-learning pipeline, tests, documentation and Git hygiene before publication.

## Overall project assessment

The project is coherent and complete for a Junior-level data-mining submission. It has a clear scope: audit candidate Persian SMS datasets, prepare a transparent modelling dataset from Zenodo PSSC v0.3, compare three appropriate Scikit-learn baselines, and explain the results. The implementation is small, readable and free of unnecessary frameworks or architectural layers.

The main remaining caveat is legal rather than technical: the source dataset declares no license. The code and documentation now make this limitation explicit and keep raw data, derived CSVs, audit snippets and model outputs out of Git.

**Readiness:** Ready to present and review as a local academic project, provided the dataset license/permission limitation is stated. It is not a production-ready SMS filter and the repository does not ship the private/raw data.

## Completeness

| Area | Status | Notes |
|---|---|---|
| Problem statement and scope | Complete | Defined in Persian and English README files and the illustrated article |
| Dataset audit | Complete | Six source categories inspected; evidence in `dataset_audit/AUDIT_REPORT.md`; reproducible `audit.py` |
| Data preparation | Complete | Read-only raw access, explicit row manifest, duplicate handling, near-duplicate grouping, fixed grouped split |
| Model training and evaluation | Complete | Three models compared; validation only on training data; fixed test evaluation once |
| Tests | Complete | New stdlib `unittest` suite with 16 tests (unit, synthetic preparation, validation and local-data checks) |
| Documentation | Complete | Persian default README, preserved English README, illustrated article, audit report, prepared-data notes, this report |
| Local data setup instructions | Complete | Fresh-clone setup and Zenodo placement are documented; data is intentionally not committed |
| Runtime verification | Complete | Preparation, training, interactive prediction, tests, audit script and English baseline were actually run |

## Code quality assessment

- **Structure:** The repository has a small, logical layout: one main Persian pipeline, one preparation script, one audit script, one separate English baseline and a tests folder. There are no unnecessary packages or framework layers.
- **Readability:** Functions are short, names are descriptive and comments mostly explain concrete decisions (for example mask mapping, near-duplicate blocking and leakage checks). Long lines flagged during review were wrapped.
- **Validation and errors:** Missing prepared data, malformed prepared CSVs, invalid labels, group leakage, identical model text across splits and missing raw database files now produce clear exceptions or user-facing messages. Assertions used for data-integrity checks were replaced with explicit `RuntimeError` messages that also work under `python -O`.
- **Dependencies:** Only `pandas`, `scikit-learn` and `matplotlib` are required. `requirements.txt` now has compatible version bounds; no new dependencies were installed.
- **No unused code found after cleanup:** The unused `decision_scores` parameter was removed, the trivial `strip_masks` helper was inlined, and duplicated character-vectorizer/LinearSVC setup was centralized in two small factory functions.
- **Style tooling:** No linter or formatter is configured in the repository, and none was installed. `compileall` succeeds and the source was reviewed manually.

## Junior Developer suitability

The implementation matches the project scope well. It uses straightforward procedural Python and three standard classifiers. `UnionFind` is small and justified for near-duplicate clustering; the `ModelResult` dataclass only groups model outputs and evaluation metadata. There are no custom ML frameworks, complex class hierarchies, configuration systems or hidden abstractions. The main pipeline can be followed from loading prepared rows to training, evaluation, plotting and interactive prediction.

The code is reasonable for a competent junior developer: it shows correct train/test separation, grouped splitting, explicit data decisions and automated checks without trying to look more advanced than necessary.

## AI-style content reviewed and changes made

- **Source comments and docstrings:** Reviewed all Python files. Retained comments that explain real implementation details (mask tokens, near-duplicate settings, read-only raw access, leakage checks). Removed a redundant helper and duplicated model setup rather than adding more abstraction.
- **Unsupported or inaccurate claims:** Corrected documentation statements that described data-integrity checks as assertions after they were converted to explicit checks; updated the English baseline description from “kept unchanged” to its accurate role; fixed the `char_wb` model description; replaced the hard-coded raw row count with a value read from the preparation summary.
- **Raw SMS content in docs:** Removed real dataset SMS snippets from `docs/ARTICLE.md` and `dataset_audit/AUDIT_REPORT.md`. The article’s normalization example is now explicitly synthetic; conflict examples in the audit report are described by message type and row IDs. The local audit JSON was already identified as containing snippets and is ignored by Git.
- **Personal/local artifacts in docs:** Removed an absolute local working-directory path from the audit report. Local-only files are no longer presented as clickable committed links.
- **Documentation length and tone:** Documentation is detailed but task-focused. Marketing language and generic filler were avoided. The Persian README uses plain technical Persian with exact counts, commands and observed results.
- **No fabricated results:** All reported metrics and example scores were compared with outputs from actual runs after the fixes.

## Machine-learning pipeline verification

1. **Prepared data:** `prepare_persian.py` produced 4,173 modelling rows from 4,324 raw rows. All 151 non-modelling rows have an explicit status and reason in `row_manifest.csv`.
2. **Split integrity:** Train contains 3,338 rows (1,714 ham / 1,624 spam, 3,160 groups); test contains 835 rows (429 ham / 406 spam, 789 groups). There are 3,949 total groups, 158 multi-row clusters and a maximum group size of 11.
3. **Leakage checks:** Train/test group overlap, normalized-key overlap, ID overlap and near-duplicate-edge overlap are zero. The prepared-data loader revalidates required columns, labels, both split values, non-empty identifiers/model text, duplicate source IDs, group splitting and cross-split duplicate model text.
4. **Normalization:** Tests cover Arabic/Persian letter variants, Persian/Arabic digit conversion, NFKC, ZWNJ/ZWJ, punctuation, mask mapping and empty content after mask removal. Comparison-key normalization is tested for parity with `audit.py`. All 4,173 modelling rows have `model_text` equal to `normalize_for_model(raw_text)`.
5. **Training isolation:** Vectorizers are fit only on training text; validation and test splits are only transformed. The selected model's `C` was chosen by 5-fold `StratifiedGroupKFold` on the training split only (`random_state=42`), selecting `C=1.0`.
6. **Evaluation:** With spam as the positive class, actual results on the fixed grouped test set are:

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) | Features |
|---|---:|---:|---:|---:|---:|
| MultinomialNB word counts | 0.9281 | 0.9139 | 0.9409 | 0.9272 | 7,634 |
| LinearSVC word 1–2 gram TF-IDF | 0.9521 | 0.9463 | 0.9557 | 0.9510 | 12,123 |
| LinearSVC char_wb 2–5 gram TF-IDF (selected) | 0.9545 | 0.9532 | 0.9532 | 0.9532 | 24,098 |

Selected-model confusion matrix: TN 410, FP 19, FN 19, TP 387 (38 errors / 835 rows). Grouped-CV means for `C` values 0.25, 0.5, 1.0 and 2.0 were accuracy 0.9446 / 0.9470 / 0.9479 / 0.9461 and F1(spam) 0.9433 / 0.9457 / 0.9466 / 0.9445.

7. **Prediction interpretation:** The interactive prompt explains that the LinearSVC decision score is not a probability and that positive values favour spam. Actual smoke-test outputs:
   - synthetic congratulatory prize message → `spam` (+1.082)
   - “سلام مامان، شب میام خونه” → `ham` (-1.779)
   - synthetic internet-package confirmation → `ham` (-1.152)
8. **Reproducibility:** Re-running the pipeline with fixed seeds produced identical metrics; a local-data test independently reproduces the selected model's confusion matrix and rounded accuracy/F1. Environment used: Python 3.12.3, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2.

## Dataset integrity findings

- **Selected source:** Zenodo PSSC v0.3, record 7832188, DOI 10.5281/zenodo.7832188.
- **Raw counts:** 4,324 rows: 2,193 ham / 2,131 spam. The actual file has 4,324 rows, not the 4,389 claimed in metadata; the changelog indicates 65 earlier rows were removed for privacy.
- **Task URL issue:** The supplied record `10091247` is unrelated. The correct record is `7832188`.
- **Row decisions:** 4,173 modelling; 120 normalized duplicates excluded; 6 contentless quarantined; 2 exact label conflicts quarantined; 23 near-duplicate conflict rows quarantined.
- **Known source limitations:** 73.8% of raw rows contain masks; 0 literal `http`/`www` URLs and only 7 rows contain any digit; no explicit license; some service/bank notification labels are ambiguous.
- **Other candidates:** Not merged. Mahdiyar overlaps almost all Zenodo content and has conflicting labels; euwars is mostly English UCI data; Amir has only 13 messages; Semnan is a word list, not messages; both classifier repositories are English UCI copies.
- **Privacy:** Raw snapshots, prepared CSVs, manifests, audit summary and results remain local and are excluded by `.gitignore`. The raw Mahdiyar snapshot contains sensitive probe examples and was never committed. Original data files were not modified or deleted.

## UI and presentation assessment

This is a command-line project. The terminal output is clean and informative: dataset counts, CV table, model comparison table, selected-model metrics, confusion matrix, classification report, misclassification count and saved artifact paths. Missing prepared data gives a clear message with the exact preparation command. Interactive input rejects empty normalized text and exits cleanly on `quit` or EOF.

The project has no web or graphical UI and no committed screenshots, so there are no mismatched UI screenshots to verify. The confusion-matrix PNG is generated locally in `results/` and is intentionally ignored by Git. Documentation relative links were checked across the final Markdown files.

## Issues discovered and fixed

1. **No automated tests:** Added `tests/test_persian_pipeline.py` using only stdlib `unittest`.
2. **Filename spelling inconsistency:** Renamed generated `modeling_rows.csv` to `modelling_rows.csv` and updated all code, tests and documentation references.
3. **Unused evaluation parameter:** Removed the unused `decision_scores` argument from `evaluate_predictions`.
4. **Duplicated feature/model setup:** Extracted `make_char_vectorizer()` and `make_linear_svc()` so CV and final training use identical settings; replaced pandas Series standard-deviation calculation with `statistics.pstdev`.
5. **Hard-coded raw row count:** Removed `raw_rows=4324` from `persian_spam.py`; the value now comes from the local preparation summary when available.
6. **Incomplete prepared-data validation:** Added checks for empty data, missing split coverage, empty key fields, groups spanning splits and identical model text in both splits.
7. **Assertion-based integrity checks:** Replaced assertions in `prepare_persian.py` with explicit `RuntimeError` messages; added mixed-label group validation and near-duplicate boundary checking.
8. **Unsafe SQLite open in audit script:** Added an existence check and opened the Zenodo SQLite database in read-only URI mode, preventing accidental file creation or writes.
9. **CWD-dependent English baseline paths:** Resolved dataset and plot paths relative to `main.py`; set Matplotlib's `Agg` backend for headless execution.
10. **Unbounded dependencies:** Added compatible version bounds in `requirements.txt`.
11. **Incomplete `.gitignore`:** Expanded it to exclude local data, raw snapshots, audit summary, results, archives, caches, environments and secret files.
12. **Documentation accuracy and privacy:** Reworked English README into `README.en.md`, wrote the complete Persian `README.md`, removed committed raw SMS snippets and broken links to ignored artifacts, documented fresh-clone data setup and exact verification commands.
13. **Minor formatting:** Wrapped overlong lines and replaced stale wording such as “kept unchanged” for `main.py`.

## Tests actually executed and results

All commands were run from the project root after the fixes:

| Command | Actual result |
|---|---|
| `.venv/bin/python dataset_audit/prepare_persian.py` | Success; 4,324 raw rows → 4,173 modelling rows; train 3,338 / test 835; 3,949 groups |
| `.venv/bin/python -m unittest discover -s tests -v` | **16 tests ran, all passed** in 1.2 s (includes local-data counts, manifest consistency, normalization round-trip and selected-model metric reproduction) |
| `.venv/bin/python persian_spam.py --no-interactive` | Success in 16.4 s; reproduced all reported metrics and saved `results/` artifacts |
| Interactive smoke test with three Persian messages and `quit` | Success; outputs `spam (+1.082)`, `ham (-1.779)`, `ham (-1.152)` as documented |
| `.venv/bin/python dataset_audit/audit.py` | Success in 22.2 s; reproduced headline counts and rewrote local `audit_summary.json` |
| `printf 'quit\n' \| .venv/bin/python main.py` | Success; English baseline trained/evaluated (accuracy 0.9857, F1-spam 0.9494 on its random split) and wrote ignored `confusion_matrix.png` |
| `.venv/bin/python -m compileall -q main.py persian_spam.py dataset_audit/audit.py dataset_audit/prepare_persian.py tests/test_persian_pipeline.py` | Passed with no syntax errors |
| Documentation link and code-fence checks | All relative links resolved and code fences balanced |
| Git status/ignore/diff inspection | Only intended source, tests, config and documentation staged; local data/results/raw files excluded |

No lint/type-check command was available or configured, so no lint tool result is claimed.

## Remaining limitations

- **License unresolved:** Written permission or a standard license from the PSSC authors is still required before data redistribution or publication. This is the largest external limitation.
- **Data is not in the repository:** A clean clone requires manually downloading PSSC v0.3 from Zenodo. Full audit reproduction additionally requires all raw snapshots; the English baseline requires the UCI file. These requirements are documented.
- **Dataset content limits:** Masking removes real URLs, phone numbers and almost all digits, so genuine URL/phone/digit-pattern learning is impossible with this dataset. Placeholder patterns may correlate with labels.
- **Label ambiguity and variance:** Some service/transactional messages remain inherently ambiguous. Metrics come from one fixed 835-row grouped test split; repeated grouped cross-validation would give a tighter estimate in future work.
- **Dependency lower bounds:** `requirements.txt` has compatible bounds, but the project was executed only with the installed versions listed above; older allowed versions were not separately tested in another environment.
- **No production features:** There is no probability calibration, model persistence, monitoring or deployment interface, and the CLI is intentionally simple.
- **Local raw snippets printed to terminal:** `persian_spam.py` prints short previews of sample misclassified test rows to the console for qualitative discussion; these previews are not written into committed files or `results/persian_test_predictions.csv`.

## Final readiness assessment

**Ready for presentation as a Junior-level data-mining project**, with the license caveat clearly visible and local data kept out of Git. The audit trail is explicit, the grouped evaluation is leakage-safe, reported metrics are reproducible from actual execution, tests cover core logic and data integrity, and the Persian README is complete and consistent with the implementation. No blocking code or documentation defects remain.
