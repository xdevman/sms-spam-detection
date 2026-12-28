# Persian SMS Spam Detection

A Data Mining project that audits candidate Persian SMS spam datasets, prepares a
transparent modelling view of the selected corpus, and classifies messages as
**ham** (not spam) or **spam** using Scikit-learn.

The selected dataset is **Zenodo PSSC v0.3** (DOI `10.5281/zenodo.7832188`,
<https://zenodo.org/records/7832188>). The dataset audit is documented in
[`dataset_audit/AUDIT_REPORT.md`](dataset_audit/AUDIT_REPORT.md).

> The default project README is in Persian: [`README.md`](README.md). This file
> keeps the English documentation.

## Documentation

- **[How this project works — simple illustrated article](docs/ARTICLE.md)** — beginner-friendly explanation with diagrams, a worked example, results and a glossary.
- **[Dataset audit report](dataset_audit/AUDIT_REPORT.md)** — full evidence on all inspected candidate sources, duplicates, labels, licenses and exclusions.
- **[Prepared data notes](dataset/persian/README.md)** — provenance and row-status summary for the modelling view.
- **[Final audit report](FINAL_AUDIT_REPORT.md)** — review findings, fixes, verification commands and remaining limitations.

The audit script writes a machine-readable `dataset_audit/audit_summary.json`
locally. It is not committed because it contains example SMS snippets.

## How it works at a glance

```mermaid
flowchart LR
    A["Raw PSSC v0.3<br/>4,324 SMS"] --> B["Audit and prepare"]
    B --> C["Modelling rows<br/>4,173"]
    C --> D["Grouped train/test split"]
    D --> E["Train<br/>3,338 rows"]
    D --> F["Test<br/>835 rows"]
    E --> G["Vectorize and train<br/>Naive Bayes / Linear SVC"]
    G --> H["Evaluate on unseen test"]
    F --> H
    H --> I["Predict a new Persian SMS"]
```

1. **Audit** the candidate datasets and choose Zenodo PSSC v0.3 (4,324 real Persian messages).
2. **Normalize** Persian/Arabic variants, preserve digits and map masks to tokens.
3. **Log every row decision:** 4,173 clean rows enter modelling; 151 duplicates, contentless rows and label conflicts are excluded/quarantined with reasons in `row_manifest.csv`.
4. **Group duplicates and near-duplicates**, then split 80/20 so the same message or template never appears in both train and test: 3,338 train / 835 test.
5. **Vectorize and train:** Multinomial Naive Bayes baseline (92.81% accuracy) vs Linear SVC with word TF-IDF (95.21%) and character n-gram TF-IDF (95.45%, selected).
6. **Predict:** a new Persian SMS goes through the same normalization and vectorizer, then the model returns `ham` or `spam`.

Read the [illustrated article](docs/ARTICLE.md) for a plain-English walkthrough and a complete example.

> **Important corrections and cautions**
>
> - The task-supplied Zenodo record `10091247` resolves to an unrelated songbird
>   supplementary file (record 11127521).  The Persian SMS corpus is record
>   **7832188**, PSSC v0.3, by Mohammadhossein Salari and Mohammad Amin Shayegan.
> - Raw row count is **4,324** (ham 2,193 / spam 2,131), not the 4,389 mentioned
>   in the paper/metadata.  The changelog says 65 earlier rows were removed for
>   privacy.
> - **License:** Zenodo declares `license: None` (open access is not a reuse
>   license).  Use this project for local academic analysis only, pending written
>   permission from the authors.  Do not redistribute the raw text messages or the
>   derived CSV files; they contain real SMS content.
> - No synthetic messages were generated in the source data and no raw snapshot was modified.

## Data files are kept local

Real SMS data, derived CSV files and generated results are **not committed** to
this repository. The reasons are privacy and the unresolved dataset license.
`.gitignore` excludes:

- `dataset/` contents except the explanatory `dataset/persian/README.md`
- `dataset_audit/raw/` and `dataset_audit/audit_summary.json`
- `results/` and generated confusion-matrix images

The preparation and training scripts recreate the derived files locally from
the raw data. See [Data setup](#data-setup-local-only) before running the
Persian pipeline.

## Dataset audit summary

The full audit inspected actual files, not just README claims. Details and
SHA-256 hashes are in [`dataset_audit/AUDIT_REPORT.md`](dataset_audit/AUDIT_REPORT.md).
Running `python dataset_audit/audit.py` regenerates the local
`dataset_audit/audit_summary.json` file (not committed).

| Candidate source | Actual size | Decision | Main reason |
|---|---:|---|---|
| **Zenodo PSSC v0.3** | **4,324 messages** (2,193 ham / 2,131 spam) | **Conditional primary dataset** | Only credible balanced Persian message corpus; no explicit license; 73.8% of rows contain masks |
| MahdiyarGHD/sms-spam-dataset | 9,469 messages (2,803 ham / 6,666 spam) | Hold / exclude as independent | After mask removal, 99.3% of Zenodo rows appear inside it; 94 conflicting-label content keys; no license; 81.5% masked and 0 digits |
| euwars/SMS | 6,258 rows; only 1,171 in Persian section | Exclude | 5,087-row English UCI prefix; 76 Persian-section rows have no Persian script; 1 corrupted row; no license; overlaps Mahdiyar |
| AmirLavasani/SpamDetection | 13 messages (8 ham / 5 spam) | Exclude | README claims 7,324+ messages but repository/history only ever had 13 |
| Semnan `persian-sms-spam-word` | 363 unique spam terms | Not a message dataset | Keyword/phrase lexicon only; MIT license; optional auxiliary feature source at most |
| `Spam Message Classifier` repos (2) | 4,999 labeled + 573 unlabeled test rows each | Exclude | English UCI data, 0 Persian characters; identical duplicated repos; test labels absent |

The chosen corpus is almost balanced (50.7% ham / 49.3% spam).  Its main
limitation for modelling is that most phone numbers, URLs, dates and digits were
replaced by placeholders such as `&number`, `&link`, `&phone` and `&time`.
There are **0 literal `http`/`www` URLs** and only **7 rows containing any
digit** in the raw corpus, so this dataset cannot support genuine URL, phone or
digit-pattern learning.

## Data preparation

`dataset_audit/prepare_persian.py` reads the raw SQLite snapshot in read-only
mode and writes the derived files under `dataset/persian/`. Every raw row is
accounted for in `dataset/persian/row_manifest.csv`; nothing is silently deleted.
The generated files are ignored by Git and stay local.

**Normalization for modelling** (applied only to derived files):

1. NFKC Unicode normalization.
2. Arabic/Persian letter unification: `ي→ی`, `ى→ی`, `ك→ک`, `ة→ه`, `أ/إ/ٱ/آ→ا`, `ؤ→و`, `ئ→ی`.
3. Persian/Arabic digits converted to ASCII digits and **kept**.
4. Diacritics, tatweel, bidi marks and BOM removed.
5. ZWNJ/ZWJ replaced by a space.
6. Zenodo masks mapped to explicit tokens: `&number→numbermask`, `&link→linkmask`, `&english→englishmask`, `&emoji→emojimask`, `&phone→phonemask`, `&name→namemask`, `&date→datemask`, `&time→timemask`.
7. Punctuation/symbols become spaces; letters and digits are preserved; Latin is lowercased; whitespace is collapsed.

**Row decisions** (raw 4,324 = 4,173 modelling + 151 not in the modelling view):

| Status in `row_manifest.csv` | Rows | Explanation |
|---|---:|---|
| `modelling` | **4,173** | Clean, unique, group-splittable rows (ham 2,143 / spam 2,030) |
| `excluded_duplicate` | 120 | Extra copies sharing a normalized key with an earlier row |
| `quarantined_contentless` | 6 | Mask-only messages with no letters or digits left |
| `quarantined_label_conflict` | 2 | Same normalized text appears once as ham and once as spam |
| `quarantined_near_conflict` | 23 | Near-duplicate cluster (character 3-gram Jaccard ≥ 0.80) contains both labels |

**Leakage-safe split:** normalized duplicates were removed and near-duplicate
clusters were grouped before splitting. `StratifiedGroupKFold` (5 folds,
`random_state=42`) was used, with fold 0 fixed as the test set:

| Split | Rows | Ham | Spam | Groups |
|---|---:|---:|---:|---:|
| Train | 3,338 | 1,714 | 1,624 | 3,160 |
| Test | 835 | 429 | 406 | 789 |
| Total modelling | 4,173 | 2,143 | 2,030 | 3,949 groups (158 multi-row clusters, max size 11) |

Group overlap, duplicate-key overlap, ID overlap and near-duplicate-edge overlap
between train and test are all zero. The preparation script raises an error if a
leakage check fails, and `load_prepared_data` in `persian_spam.py` validates the
split again before training. `dataset/persian/modelling_rows.csv` contains the
fixed split used by the model script.

## Models and results

`persian_spam.py` fits vectorizers on the training split only, transforms the
fixed test split, and evaluates spam as the positive class.  Three models are
compared:

| Model | Features | Test accuracy | Precision (spam) | Recall (spam) | F1 (spam) | Feature dim |
|---|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes (baseline) | Word counts | 0.9281 | 0.9139 | 0.9409 | 0.9272 | 7,634 |
| Linear SVC | Word 1–2 gram TF-IDF | 0.9521 | 0.9463 | 0.9557 | 0.9510 | 12,123 |
| **Linear SVC (selected)** | **Character `char_wb` 2–5 gram TF-IDF** | **0.9545** | **0.9532** | **0.9532** | **0.9532** | 24,098 |

The selected model's regularization `C=1.0` was chosen using 5-fold grouped CV
on the training split only (`C ∈ {0.25, 0.5, 1.0, 2.0}`; mean CV accuracy 0.9479,
mean CV F1(spam) 0.9466).  The test split was not used for hyperparameter
selection.

**Selected model confusion matrix (test, n=835):**

|  | Predicted ham | Predicted spam |
|---|---:|---:|
| **Actual ham** | 410 | 19 |
| **Actual spam** | 19 | 387 |

- Errors: **38 / 835** (19 ham messages flagged as spam, 19 spam missed).
- Running the script writes `results/persian_confusion_matrix.png` locally
  (ignored by Git).
- Qualitative error examples are printed by the script and listed by ID in
  `results/persian_metrics.json` (also generated locally). Typical errors are
  legitimate service or order notifications classified as spam, and
  promotional/bank/telecom messages classified as ham. Because masks remove the
  actual numbers, links and names, some borderline messages are hard to
  distinguish from the masked text alone.

**Why grouped evaluation matters:** the raw corpus has 101 normalized duplicate
groups and 349 near-duplicate pairs.  A plain random split would place copies or
near-copies of the same message in both train and test and overstate accuracy.
The test metrics above are therefore more conservative and more trustworthy.

## Project structure

```text
sms-spam-detection/
├── README.md                       # Persian README (default)
├── README.en.md                    # English README
├── FINAL_AUDIT_REPORT.md           # final review and verification report
├── requirements.txt
├── main.py                         # separate English UCI baseline
├── persian_spam.py                 # Persian modelling, evaluation, custom prediction
├── tests/
│   └── test_persian_pipeline.py    # stdlib unittest suite
├── docs/
│   └── ARTICLE.md                  # illustrated explanation with diagrams and example
├── dataset/                        # local data only (ignored except README)
│   ├── SMSSpamCollection           # original English UCI data (not used by Persian pipeline)
│   └── persian/                    # derived Zenodo PSSC v0.3 view (generated locally)
│       ├── modelling_rows.csv      # fixed train/test rows for modelling
│       ├── row_manifest.csv        # every raw row with status/reason
│       ├── preparation_summary.json
│       └── README.md               # tracked explanatory file
├── dataset_audit/
│   ├── AUDIT_REPORT.md             # full dataset audit report
│   ├── audit.py                    # reproducible audit script
│   ├── prepare_persian.py          # builds dataset/persian/
│   ├── audit_summary.json          # generated locally, ignored by Git
│   └── raw/                        # untouched raw snapshots, local only
└── results/                        # generated locally, ignored by Git
    ├── persian_metrics.json
    ├── persian_model_comparison.csv
    ├── persian_test_predictions.csv
    └── persian_confusion_matrix.png
```

## Data setup (local only)

The raw SMS snapshot and derived data are not in this repository. To run the
Persian pipeline:

1. Download **PSSC v0.3** from Zenodo record
   [7832188](https://zenodo.org/records/7832188).
2. Place `PSSCv0.3.sqlite3` (and, if you want to rerun the full audit,
   `README.md` and `source_metadata.json`) in
   `dataset_audit/raw/zenodo_7832188/`.
3. Run the preparation script below. It reads the SQLite file in read-only mode
   and creates `dataset/persian/modelling_rows.csv` and the other local files.

Running `dataset_audit/audit.py` additionally needs the raw snapshots of all
inspected sources under `dataset_audit/raw/` as described in the audit report.
The English baseline in `main.py` needs the UCI SMS Spam Collection file
`SMSSpamCollection` placed at `dataset/SMSSpamCollection`.

## Installation and running

Prerequisites: Python 3.10+ and Git.

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Regenerate the audited preparation view (after data setup)
python dataset_audit/prepare_persian.py

# 2. Run Persian model comparison, evaluation, and save results
python persian_spam.py

# Non-interactive mode (CI / scripted runs)
python persian_spam.py --no-interactive

# Run the test suite (local-data tests skip automatically if data is absent)
python -m unittest discover -s tests -v
```

After evaluation, the interactive prompt accepts Persian SMS text and predicts
`ham` or `spam` with a LinearSVC decision score (positive scores favour spam).
Type `quit` to exit. Custom input is normalized with the same function used for
training.

Example session from the actual implementation:

```text
Enter an SMS message: تبریک! شما برنده جایزه ویژه شدید، برای دریافت جایزه کلیک کنید
Prediction: spam (decision score +1.082; >0 = spam)
Enter an SMS message: سلام مامان، شب میام خونه
Prediction: ham (decision score -1.779; >0 = spam)
Enter an SMS message: quit
Goodbye!
```

To re-run the full dataset audit (requires all local raw snapshots):

```bash
python dataset_audit/audit.py
```

## Evaluation metrics

Spam is the positive class.

| Metric | Meaning |
|---|---|
| **Accuracy** | Fraction of all test messages classified correctly |
| **Precision (spam)** | Of messages predicted spam, the fraction actually spam |
| **Recall (spam)** | Of actual spam messages, the fraction caught |
| **F1 (spam)** | Harmonic mean of spam precision and recall |
| **Confusion matrix** | Rows = actual labels, columns = predicted labels |

## Limitations and next steps

- **License unresolved:** obtain written permission or an explicit license from
  the Zenodo authors before publishing results or sharing the data. Keep
  `dataset_audit/raw/`, derived CSV files and raw message text out of public
  repositories; the included `.gitignore` already excludes them.
- **Masks limit features:** numeric, URL and phone signals are absent/masked in
  the source; adding unmasked Persian SMS data (after licensing/privacy review)
  would be needed for URL/phone-aware detection.
- **Label noise:** 2 exact conflicting rows and 23 near-duplicate conflict rows
  were quarantined; some subtle annotation ambiguity remains in service/bank
  notifications.
- **Single fixed test fold:** the 835-row test set gives useful but not
  low-variance estimates; grouped cross-validation on training data was used for
  hyperparameter selection.  A final production study should report repeated
  grouped CV across all folds after license clearance.

## Original English UCI baseline

The original beginner-oriented English SMS project remains in `main.py` with
`dataset/SMSSpamCollection` (UCI SMS Spam Collection, 5,574 messages). It is
kept as a separate reference baseline and is not part of the Persian pipeline.
Its dataset path is resolved relative to the script, and running `python main.py`
still produces the English `confusion_matrix.png` in the project root.
