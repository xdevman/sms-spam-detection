# Persian SMS Spam/Ham Dataset Audit

**Audit date:** 2026-12-28
**Status:** Dataset audit complete. No ML model was trained during the audit phase (see Post-audit update at the end for the subsequent modelling step). No original dataset file was modified. No record was silently dropped, and no synthetic message was generated. SMS examples are intentionally omitted from this report; the local-only `audit_summary.json` contains the detailed snippets.

---

## 1. Executive summary

The audit inspected the raw files of every requested source instead of relying on README or paper claims. The main findings are:

- **The Zenodo URL given in the assignment (`zenodo.org/records/10091247`) is wrong for this task.** It resolves to an unrelated songbird supplementary file (record 11127521). The Persian SMS dataset is **record 7832188, PSSC v0.3** (DOI `10.5281/zenodo.7832188`, concept DOI `10.5281/zenodo.7832187`), by Mohammadhossein Salari and Mohammad Amin Shayegan. That record was snapshotted and audited instead.
- **Zenodo PSSC v0.3 is the only usable stand-alone Persian message corpus.** It has **4,324 actual rows**: **2,193 ham / 2,131 spam** (50.7% / 49.3%). Its metadata says 4,389 rows, but the changelog and database confirm 65 earlier rows were removed for privacy. It has no explicit license (`license: None`), 3,193 masked rows (73.8%), 101 normalized duplicate groups, and one duplicate group with conflicting labels. **Conditional include as the primary candidate**, subject to licensing and duplicate/conflict handling.
- **MahdiyarGHD/sms-spam-dataset is not an independent corpus.** It has **9,469 actual rows** (6,666 spam / 2,803 ham), but after removing placeholder tokens, **4,295 of the 4,324 Zenodo rows (99.3%)** match a Mahdiyar row. There are 94 conflicting-label content keys between them. It also has no license, 81.5% placeholder-containing rows, 0 digits, 36 contentless rows, and 2 empty messages. **Hold/exclude as an independent source.**
- **euwars/SMS is mostly an English UCI copy.** Of **6,258 rows**, the first **5,087 are English UCI SMS** (98.6% of them also appear in the project's local UCI copy). Only **1,171 rows** (lines 5088–6258) are the Persian section, of which 76 contain no Persian script, one is corrupted, and the section overlaps heavily with Mahdiyar. The file format also contradicts its README. No license. **Exclude.**
- **AmirLavasani/SpamDetection claims more than 8,000 messages, but only 13 messages exist in the repository** (5 spam / 8 ham), across its full 8-commit history. MIT licensed, but far too small and unverifiable. **Exclude.**
- **Semnan `persian-sms-spam-word` is a 363-term spam word/phrase list, not an SMS message dataset.** MIT licensed. **Not eligible as a message corpus; optional auxiliary lexicon only.**
- **Both "Spam Message Classifier" repositories are English UCI classifiers with no Persian characters.** Their data files are identical and their test set is unlabeled; `output.csv` is predictions, not ground truth. **Exclude.**
- **Legal conclusion:** Zenodo, Mahdiyar and euwars have no explicit dataset license. Open access or a README statement saying "research purposes" is not a license. Combining or redistributing their data cannot be assumed legal without explicit permission from the authors. MIT licenses cover the MIT-licensed repositories, but those are either too small or not Persian SMS data.

---

## 2. Sources, snapshots and provenance

Raw snapshots are preserved byte-for-byte under `dataset_audit/raw/<source>/`. Each GitHub snapshot includes `SOURCE.json` with the repository URL, full commit SHA, commit date, and per-file SHA-256. The Zenodo snapshot includes `source_metadata.json` as returned by the Zenodo API.

| Label in this report | Source / URL | Snapshot reference | Main data files present | Audit role |
|---|---|---|---|---|
| Zenodo / PSSC v0.3 | https://zenodo.org/records/7832188 · DOI 10.5281/zenodo.7832188 | Version 0.3, published 2023-04-15; API record 7832188; concept 7832187 | `PSSCv0.3.sqlite3`, `README.md`, `source_metadata.json` | Primary Persian candidate |
| Mahdiyar | https://github.com/MahdiyarGHD/sms-spam-dataset | Commit `bec9af174c287a60a4e6261a1a2ec9bbc816d387`, 2026-12-24 | `data.json`, `Trainer/`, `Normalizer/`, README | Independent-source check / hold |
| euwars | https://github.com/euwars/SMS | Commit `61aa9c9b6fe2b22a15df179eb5767584258157ec`, 2017-09-26 | `Archive.txt`, `README.md` | Excluded |
| Amir | https://github.com/AmirLavasani/SpamDetection | Commit `2ca4b0dc8f2242009df92c42c0b29f0af2199a69`, 2018-12-16 | `data/spam_norm.txt`, `data/not_spam_norm.txt`, scripts, `LICENSE` | Excluded |
| Semnan lexicon | https://github.com/semnan-university-ai/persian-sms-spam-word · Kaggle DOI 10.34740/kaggle/dsv/1802570 | Commit `7172c7b3a1ff75d1ee58bddced8f09d10cd93d02`, 2022-08-16 | `spam-words.txt`, `spam-words.json`, `LICENSE`, README | Not a message corpus |
| masoudjawnf classifier | https://github.com/masoudjawnf/Spam-Message-Classifier | Commit `f71062213e4015089659e0a5c9fa547336e1a6f6`, 2025-11-03 | `train.csv`, `test.csv`, `output.csv`, `SpamREC.py`, `LICENSE` | Excluded (English UCI) |
| sanaz-all classifier | https://github.com/sanaz-all/spam-message-classifier | Commit `3a7208c0f7b3b4436885235d6e41885fdca80df9`, 2025-11-01 | Same data files as masoudjawnf, `LICENSE` | Excluded (English UCI) |

GitHub search notes: the query for `"Persian SMS Spam Word"` led to the Semnan repository. The combined `"Spam Message Classifier" Persian` query returned no results at audit time; the two classifier repositories above were nevertheless inspected from the search results and both proved to be English UCI projects. GitHub search results are not exhaustive and API rate limits affected some queries, so this audit covers only the requested/inspected sources.

---

## 3. Audit methodology

The reusable audit script is `dataset_audit/audit.py`; its complete machine-readable output is `dataset_audit/audit_summary.json`. It reads the snapshots only and never writes to them.

### 3.1 Record identifiers and comparability

Each record keeps its own source prefix: `zenodo:<SQLite id>`, `mahdiyar:<1-based index in data.json>`, `euwars:<line number>`, `amir:<spam|ham>:<line>`. Datasets were analyzed separately and never merged in the raw snapshots.

### 3.2 Normalization used for audit comparison only

The following normalization key was used **only to compare texts across/within sources**; it did not overwrite any raw text:

1. Unicode NFKC normalization.
2. Unify Arabic/Persian letter variants: `ي→ی`, `ى→ی`, `ك→ک`, `ة→ه`, `أ→ا`, `إ→ا`, `ٱ→ا`, `آ→ا`, `ؤ→و`, `ئ→ی`.
3. Convert Persian and Arabic-Indic digits to ASCII digits `0–9`.
4. Remove Arabic diacritics (`U+064B–U+065F`), superscript alef (`U+0670`), tatweel (`U+0640`), Arabic letter mark, bidi marks and BOM.
5. Replace ZWNJ (`U+200C`) and ZWJ (`U+200D`) with a space.
6. Replace punctuation and symbols with spaces; **keep all letters and digits**. URLs, phone numbers and numeric patterns are not deleted by this step, although URL punctuation is turned into spaces for key construction.
7. Lowercase Latin letters.
8. Collapse repeated whitespace and trim.

All raw-file checks (character counts, literal `http`/`www`, digits, URLs, formats) were computed **before** normalization. Digits and letters were preserved by the comparison key, but the audit found that the source creators had already removed or masked almost all actual URLs, phone numbers and digits. That is a property of the raw data, not something discarded by this audit.

For cross-source content checks, a second "core" key was made by removing dataset-specific placeholders first and then applying the normalization above:

- Zenodo masks: `&number`, `&link`, `&english`, `&emoji`, `&phone`, `&name`, `&date`, `&time` (and prefixed variants matched by `&name[A-Za-z_]*`).
- Mahdiyar placeholders: `[RANDOM_NUMBER]`, `[LINK_REMOVED]`, `[MASKED_NUMBER]`, `[DATE]`, `[TIME]`, `[ENGLISH]`, `[USSD_REMOVED]`, `[NAME]`.

Removing placeholders is deliberately aggressive and can create approximate matches among very short or placeholder-heavy texts. Counts after placeholder removal therefore indicate content overlap and are not a formal record-identity mapping.

### 3.3 Duplicates and conflicts

- **Raw exact duplicates:** records with byte-identical text within the same dataset.
- **Normalized duplicates:** records in the same dataset with the same comparison key. `extra_rows = total rows − number of groups`.
- **Conflicting duplicate group:** a normalized-duplicate group containing both `ham` and `spam` labels.
- **Near duplicates:** distinct normalized keys compared with character 3-gram Jaccard similarity ≥ 0.80. Candidate pairs were found with blocking using the 25 rarest 3-grams per text among shingles occurring in 2–150 documents. Counts are **pairs**, not unique messages, and the blocking is an approximate recall-oriented search.

### 3.4 Missing/invalid records

- **Invalid label:** label not in the accepted set (`ham`/`spam`, with Mahdiyar's `0→ham`, `1→spam` mapping) or missing.
- **Empty text:** text is empty/whitespace-only or null.
- **Contentless:** after removing known mask placeholders and applying the comparison normalization, no letters or digits remain.
- **Malformed line:** a data line that cannot be parsed into label + text (relevant to euwars).

---

## 4. Per-source findings

### 4.1 Zenodo PSSC v0.3 — primary candidate

**Source URL:** https://zenodo.org/records/7832188 (DOI `10.5281/zenodo.7832188`)
**Authors:** Mohammadhossein Salari; Mohammad Amin Shayegan (Department of Computer Engineering, Islamic Azad University, Shiraz Branch)
**Title (Persian):** بهبود تشخیص هرزپیامک در پیامک‌های فارسی با ارائه یک پایگاه داده جامع
**Snapshot:** Zenodo record 7832188, version 0.3, publication date 2023-04-15 (API `created` 2023-04-15, `modified` 2025-11-08).

> **URL mismatch warning:** The task-supplied URL https://zenodo.org/records/10091247 redirects to Zenodo record **11127521** ("Nest usurpation and adult mortality in a secondary cavity-nesting songbird – Supplementary File 2"), which is unrelated to Persian SMS. The correct PSSC record matching the dataset name, authors, SQLite schema and ~4,324 rows is **7832188**. The wrong URL is not usable for this assignment.

| Audit item | Finding |
|---|---|
| **Actual record count** | **4,324 rows** in SQLite table `SMS(id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT UNIQUE, label TEXT)` |
| **Label distribution** | **ham 2,193 (50.72%) / spam 2,131 (49.28%)** — almost balanced |
| **Missing / invalid** | 0 null texts, 0 null labels, 0 empty texts, 0 invalid labels, 0 malformed rows |
| **Contentless records** | **6**, all labeled `ham`: IDs `zenodo:359` (`&name &phone`), `2091` (`&emoji&emoji`), `2124` (`&number &name`), `2142` (`&emoji&emoji&emoji`), `2165` (`&name`), `3779` (`&number`) |
| **Raw exact duplicates** | **0** groups / 0 extra rows (consistent with the `text UNIQUE` constraint) |
| **Normalized duplicates** | **101 groups**, **121 extra rows**, **222 rows involved**; **1 conflicting-label group / 2 rows** |
| **Near duplicates** | **349 pairs**; **14 conflicting-label pairs** |
| **License** | **No license specified** — Zenodo metadata has `license: None`; `access_right: open`. Open access alone is not a reuse license. |

**Actual vs reported size.** Zenodo metadata/description and the associated paper mention 4,389 messages, and the README changelog says messages were removed from PSSC v0.2 for privacy concerns and that v0.3 contains 4,324 messages. The SQLite file contains exactly **4,324**; the 65-row difference is consistent with that privacy removal (4,389 − 65 = 4,324). The reported 2,193 spam / 2,196 ham split from the task also does not match the file: the file is 2,193 ham / 2,131 spam.

**Duplicate and conflict examples.**

- Normalized conflict group: rows `zenodo:2709` and `zenodo:3649` contain the same clinic survey message after normalization; one is labeled `spam` and the other `ham`.
- Near-duplicate conflicts involve similar pharmacy/discount messages appearing as both ham and spam. Exact pairs are stored only in the local `audit_summary.json`.

**Formatting and masking.**

- Masks: **3,193 / 4,324 rows (73.8%)** contain at least one `&...` mask. Rows containing each mask: `&number` 2,299; `&link` 1,545; `&english` 585; `&emoji` 439; `&phone` 417; `&name` 360; `&date` 290; `&time` 220.
- Genuine URLs: **0** rows containing `http` or `www`; only **7** rows contain any digit (3 with 4+ digits). Phone/URL/number content is thus already replaced by tokens such as `&phone`, `&link`, `&number`.
- Formatting: CRLF line breaks in 2,929 rows (2,931 with any newline), ZWNJ in 1,050, Arabic yeh `ي` in 474, Arabic kaf `ك` in 228, diacritics in 91, tatweel in 8, multiple internal spaces in 401, U+FFFD replacement character in 2, emoji in 1.
- Script after mask removal: 4,308 Persian-only; 10 Persian + Latin; 6 no letters.

**Quality issues.** Very high mask/placeholder rate; 101 normalized duplicate groups; 14 near-conflict pairs; 6 contentless rows; a small number of encoding/normalization inconsistencies; labels are not fully consistent even inside this single-source corpus. Because numeric/URL/phone content is masked, a model trained only on this dataset cannot genuinely learn URL, phone-number or digit-pattern behavior; it can only learn where placeholder tokens occur. Placeholder tokens may also act as label-correlated shortcuts.

**Inclusion recommendation:** **INCLUDE conditionally as the primary dataset.** Required conditions: clarify/obtain a license or written permission; cite DOI and authors; retain provenance; flag/quarantine duplicate groups (especially the 1 conflicting group) with an explicit decision log; flag the 6 contentless rows rather than silently dropping them. Do not present this as a fully clean or openly licensed dataset until permission is confirmed.

---

### 4.2 MahdiyarGHD/sms-spam-dataset — hold / not independent

**Source URL:** https://github.com/MahdiyarGHD/sms-spam-dataset
**Snapshot:** commit `bec9af174c287a60a4e6261a1a2ec9bbc816d387`, 2026-12-24
**Data file:** `data.json` (JSON list of objects with `Text` and `Label`; raw `Label` is integer: `1` = spam, `0` = ham).

| Audit item | Finding |
|---|---|
| **Actual record count** | **9,469 rows** |
| **Label distribution** | **spam 6,666 (70.42%) / ham 2,803 (29.58%)** — imbalanced toward spam |
| **Missing / invalid** | 0 null texts/labels; 0 invalid labels; **2 empty texts** (indices `mahdiyar:3377` and `mahdiyar:3428`, both `ham`) |
| **Contentless records** | **36** (2 empty + 34 placeholder-only), split **31 ham / 5 spam**. Spam examples: `[LINK_REMOVED]`; ham examples: `[ENGLISH] [ENGLISH] ...`, `[MASKED_NUMBER]`-style messages |
| **Raw exact duplicates** | **80 groups / 92 extra rows / 172 rows involved** |
| **Normalized duplicates** | **131 groups / 165 extra rows / 296 rows involved**; **3 conflicting-label groups / 11 rows** |
| **Near duplicates** | **582 pairs**; **3 conflicting-label pairs** |
| **License** | **None.** No `LICENSE` file in the repository or snapshot; README says "collected for research purposes" and gives a Google Form "Data offer" link. This is not a formal open-source/data license. |

**Duplicates and conflicting groups (examples).**

- `[LINK_REMOVED]`: 6 rows (5 spam + 1 ham), demonstrating that placeholder-only messages cannot reliably carry a label.
- A balance-expiry / call-charge notification (same content key as euwars): 3 rows (1 spam + 2 ham).
- Clinic survey message (same as the Zenodo conflict): 2 rows (1 spam + 1 ham).
- The 2 empty messages are both ham.

**Masks and normalization inside the source.** The repository's `Normalizer/TextNormalizer.cs` replaces URLs (`[LINK_REMOVED]`), phone numbers (`[MASKED_NUMBER]`), emojis (removed), dates/times (`[DATE]`/`[TIME]`), USSD codes (`[USSD_REMOVED]`), all digit runs (`[RANDOM_NUMBER]`) and English words (`[ENGLISH]`) before data are stored/trained.

- **7,717 / 9,469 rows (81.5%)** contain at least one placeholder. Rows containing each placeholder: `[RANDOM_NUMBER]` 5,799; `[LINK_REMOVED]` 4,471; `[ENGLISH]` 1,690; `[MASKED_NUMBER]` 1,000; `[NAME]` 744; `[USSD_REMOVED]` 607; `[DATE]` 349; `[TIME]` 296.
- **0 rows contain any digit; 0 rows contain `http`/`www` or URL-like domains.**
- Other quality issues: 29 rows with U+FFFD; 232 with diacritics; 28 with tatweel; 1 row with leading/trailing whitespace; no ZWNJ; no newline characters.
- Script after mask removal: 9,433 Persian-only; 36 no letters.

**Overlap with other sources.**

- Against Zenodo, after placeholder removal: **4,122 shared content keys**, involving **4,295 Zenodo rows (99.3% of Zenodo)** and **4,313 Mahdiyar rows (45.6% of Mahdiyar)**. Of these keys, **94 have conflicting or mixed labels**.
- Exact normalized keys without placeholder removal: **1,315 shared keys**, 1,334 Zenodo rows and 1,339 Mahdiyar rows, **38 conflicting keys**. The lower count reflects different mask tokens (`&link` vs `[LINK_REMOVED]`).
- Against euwars Persian section: **723 shared content keys** (744 Mahdiyar rows / 730 euwars rows), **14 conflicting keys**; exact normalized overlap: 321 keys / 6 conflicts.
- Cross-source near duplicates: **2,087 pairs with Zenodo / 59 conflicts**; **331 pairs with euwars Persian section / 29 conflicts**.

**Cross-source label conflict examples (Zenodo vs Mahdiyar):**

- A promotional/credit message — Zenodo `spam`, Mahdiyar `ham`.
- A Snapp driver/trip notification — Zenodo `spam`, Mahdiyar `ham`.
- An administrative announcement — Zenodo `ham`, Mahdiyar `spam`.
- Clinic survey message — mixed (`ham`/`spam`) across both sources.

**Privacy note.** The snapshot includes `Trainer/probes.json` with 23 message-like examples containing realistic card/account/phone-like numbers and names. They are **not** in `data.json`, but they are tracked in the repository. They were not used as training data and must not be redistributed or published; treat the raw snapshot as sensitive.

**Inclusion recommendation:** **HOLD / EXCLUDE as an independent dataset.** Conditional use only after (a) explicit license/permission, (b) deduplication against Zenodo and euwars with provenance, (c) adjudication of the 94 Zenodo content-conflict keys and the internal conflicts, and (d) a decision on the 36 contentless rows. Even then, it adds very little unique data beyond Zenodo and loses numeric/URL/phone features due to its normalizer. It should never be combined with Zenodo as if the two were independent samples.

---

### 4.3 euwars/SMS — excluded

**Source URL:** https://github.com/euwars/SMS
**Snapshot:** commit `61aa9c9b6fe2b22a15df179eb5767584258157ec`, 2017-09-26 (single commit)
**Data file:** `Archive.txt`; README claims `Layout: 0|1 Message` and "Farsi SMS dataset".
**Actual format:** tab-separated `<label>\t<text>` where labels are the strings `ham` and `spam` (not `0|1`). This README/data mismatch is itself a provenance red flag.

| Audit item | Full file | English prefix (lines 1–5087) | Persian section (lines 5088–6258) |
|---|---|---|---|
| **Actual rows** | **6,258** | **5,087** | **1,171** |
| **Ham / spam** | 4,725 / 1,533 | 4,500 / 587 | 225 / 946 |
| **Malformed / empty / invalid labels** | 0 / 0 / 0 | — | — |
| **Raw exact duplicates** | 10 groups / 12 extra rows | — | 10 groups / 12 extra rows / 22 rows |
| **Normalized duplicates** | 10 groups / 12 extra rows; 4 conflicting groups / 9 rows | — | 10 groups / 12 extra rows; 4 conflicting groups / 9 rows |
| **Near duplicates** | not computed on full file | — | 78 pairs; 3 conflicting pairs |
| **Contentless** | 0 | — | 0 |

**English prefix is a copy of UCI SMS Spam Collection.** The first line containing Persian script is **line 5088**. The 5,087 rows before it are English. After letters-only normalization, **5,086 of 5,087** match the project's local UCI dataset (`dataset/SMSSpamCollection`) and have labels consistent with UCI. The one unmatched line is line 11: `your order with call pizza will be delivered in ca minutes` (ham). Thus the majority of the file is an English dataset already present in the project, not Persian data.

**Persian section quality issues.**

- Script composition: **733 Persian-only**, **362 Persian + Latin**, **76 Latin-only** (no Persian script). The Latin-only rows include romanized Persian/English, OTP-style and promotional messages.
- One corrupted/garbled row: line **5338** contains mostly `ø`/`u` characters and Latin junk ending in a URL fragment (`http i l ir getlenz`), labeled spam.
- No digits, no URLs, no punctuation, no emoji; 1 ZWNJ; 10 diacritics; 8 tatweel; 0 U+FFFD.
- 4 internal conflicting-label groups / 9 rows (described below).

**Overlaps.**

- With Mahdiyar: **723 shared content keys after placeholder removal** (744 Mahdiyar rows / 730 euwars rows), **14 label conflicts**; exact normalized overlap 321 keys / 6 conflicts.
- With Zenodo: 8 shared content keys (11 rows each side), **2 conflicts**; exact normalized overlap 2 keys / 0 conflicts.
- Cross-source near pairs: 331 with Mahdiyar / 29 conflicts; 2 with Zenodo / 1 conflict.

**Internal label conflicts (Persian section):**

- A balance-expiry / call-charge notification — 1 spam / 2 ham.
- A Saman bank card-purchase withdrawal alert — 1 spam / 1 ham.
- A weekly internet-package usage notification — 1 spam / 1 ham.
- An Irancell SIM registration notification — 1 spam / 1 ham.

**License:** **No license.** No `LICENSE` file; GitHub license is `None`. README contains no terms.

**Inclusion recommendation:** **EXCLUDE.** It is not a Persian corpus as published (81.3% English prefix duplicating UCI), has a format/README mismatch, a corrupted row, 76 rows without Persian script, no license, internal label conflicts, and heavy overlap with Mahdiyar. If any part were ever considered, only lines 5088+ with verified Persian script and cleaned corruption would be defensible — but the licensing and overlap problems remain.

---

### 4.4 AmirLavasani/SpamDetection — excluded

**Source URL:** https://github.com/AmirLavasani/SpamDetection
**Snapshot:** commit `2ca4b0dc8f2242009df92c42c0b29f0af2199a69`, 2018-12-16
**License:** **MIT License**, Copyright (c) 2018 AmirLavasani.

| Audit item | Finding |
|---|---|
| **README claim** | "more than 8,000 short text messages sampled from 5 different mobile phones", manually labeled; spam 4,342 / not-spam 2,982 (= 7,324 stated samples); normalized, punctuation omitted, truncated to 30 words |
| **Actual data files** | `data/spam_norm.txt` = **5 lines**; `data/not_spam_norm.txt` = **8 lines** |
| **Actual record count** | **13 messages** total: **spam 5 / ham 8** |
| **History check** | Full repository history (8 commits) contained no larger copy of the data files; only these 13 messages ever existed |
| **Missing / invalid** | 0 empty, 0 invalid labels, 0 malformed rows, 0 duplicates (raw, normalized, or near) |
| **Features/format** | All 13 are Persian-only; 0 digits, 0 URLs, no masks; short texts (length range 4–108 chars; median 30). Pre-normalized/truncated per README |
| **Overlap** | 1 normalized key shared with Zenodo (1 row each, same label); 1 shared with Mahdiyar (1 row each, same label); 0 with euwars Persian section |

**Quality issues.** The README's claimed dataset size (7,324 or >8,000) is not present anywhere in the repo; only 13 rows exist. The training scripts reference the 5-line and 8-line files and cannot reproduce the reported 89%/96% accuracies. There is not enough data for meaningful training, validation, or fair comparison. The code/model artifacts do not substitute for missing data.

**Inclusion recommendation:** **EXCLUDE.** MIT licensing is good, but the actual data are far too small and the claimed corpus is unverifiable/missing. It cannot be included as a dataset; at most it is a code/preprocessing reference.

---

### 4.5 Semnan `persian-sms-spam-word` — not an SMS message dataset

**Source URL:** https://github.com/semnan-university-ai/persian-sms-spam-word
**Snapshot:** commit `7172c7b3a1ff75d1ee58bddced8f09d10cd93d02`, 2022-08-16 (archived repository)
**Kaggle DOI:** `10.34740/kaggle/dsv/1802570`
**License:** **MIT License**, Copyright (c) 2020 Amir Shokri.
**Content:** spam keyword/phrase lexicon only (`spam-words.txt`, `spam-words.json`); no messages, no per-message labels, no train/test split.

| Audit item | Finding |
|---|---|
| **TXT entries** | **377 entries** → **363 unique terms**; **14 duplicate extra entries** across 13 repeated terms (`ویژه` appears 3 times; `تخفیف`, `هدیه`, `درآمد`, `رضایت`, `تدارکات`, `اقدام به`, `برنده`, `بهترین`, `رایگان`, `فرصت`, `هیجان انگیز`, `شگفت انگیز` each appear twice) |
| **JSON entries** | **377 entries**; **369 unique raw**; **363 unique after stripping outer whitespace**; **9 entries** have outer whitespace; **sets equal to TXT after stripping** |
| **JSON metadata keys** | `author`, `email`, `update_time`, `spamWord` |
| **Missing/invalid/labels** | Not applicable — there are no message rows or message labels |
| **License** | MIT; README gives author Amir Shokri, email, last update 1 January 2021 |

**Quality issues.** It is a small, dated, positive-only keyword list with duplicate entries and whitespace inconsistencies; it cannot measure spam detection performance. If used as features, its terms may overlap with held-out messages and create leakage.

**Inclusion recommendation:** **EXCLUDE from the message dataset.** Optional auxiliary lexicon only, with MIT attribution and documented caveat that it is not a labeled corpus.

---

### 4.6 "Spam Message Classifier" repositories — excluded (English UCI)

**Sources and snapshots:**

- https://github.com/masoudjawnf/Spam-Message-Classifier — commit `f71062213e4015089659e0a5c9fa547336e1a6f6`, 2025-11-03; MIT License Copyright (c) 2025 masoud.
- https://github.com/sanaz-all/spam-message-classifier — commit `3a7208c0f7b3b4436885235d6e41885fdca80df9`, 2025-11-01; MIT License Copyright (c) 2025 Sanaz.

Despite README titles saying "SMS Spam Classifier" and "Spam Message Classifier", the data are the **English UCI SMS Spam Collection**; the README does not indicate Persian content.

| Audit item | masoudjawnf | sanaz-all |
|---|---|---|
| **`train.csv`** | 4,999 labeled rows: ham 4,326 / spam 673; header `v1,v2,,,` (extra empty columns) | Identical data |
| **`test.csv`** | 573 rows, **unlabeled**; header `v2,,,` (text is the first column) | Identical data |
| **`output.csv`** | 573 model predictions: `Not Spam` 506 / `Spam` 67 | Identical data |
| **Persian characters** | **0** in train and test messages | **0** |
| **Match to local UCI** | 4,436 / 4,999 train rows and 518 / 573 test rows exact matches | Same |
| **Shared file hashes** | `train.csv` SHA-256 `df0aecc4...`, `test.csv` `e2e5683e...`, `output.csv` `ce8daae3...` | Same hashes as masoudjawnf |

**Quality issues.** Not Persian at all; only English UCI data (already present in the project); test labels are missing, so `output.csv` predictions cannot be used as ground truth; both repos duplicate the same data and each other; CSV encoding artifacts occur (e.g., `£` rendered as `å£` under cp1252); extra empty CSV columns appear in headers. Model accuracy claims (~98%) are not a substitute for an actual Persian dataset.

**Inclusion recommendation:** **EXCLUDE.** They do not meet the Persian SMS dataset requirement, and their test set is unlabeled.

---

## 5. Duplicate and overlap summary

### 5.1 Within-dataset duplicate and quality summary

| Dataset | Actual rows | Ham / Spam | Raw exact dups (groups / extra) | Normalized dups (groups / extra) | Conflict groups / rows | Near pairs / conflict pairs | Contentless | Masked rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zenodo PSSC v0.3 | 4,324 | 2,193 / 2,131 | 0 / 0 | 101 / 121 | 1 / 2 | 349 / 14 | 6 | 3,193 |
| Mahdiyar | 9,469 | 2,803 / 6,666 | 80 / 92 | 131 / 165 | 3 / 11 | 582 / 3 | 36 | 7,717 |
| euwars Persian section | 1,171 | 225 / 946 | 10 / 12 | 10 / 12 | 4 / 9 | 78 / 3 | 0 | 0 |
| euwars full file | 6,258 | 4,725 / 1,533 | 10 / 12 | 10 / 12 | 4 / 9 | not computed | 0 | 0 |
| Amir | 13 | 8 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0 |

Note: all euwars raw/normalized duplicates and conflicts occur in the Persian section. Mahdiyar normalized duplicates include the 2 empty rows and placeholder-only rows.

### 5.2 Exact normalized cross-source overlap

Rows are row-level counts; within-source duplicates mean one shared key can involve several rows on each side.

| Pair | Shared keys | Rows in first | Rows in second | Same single label | Conflicting / mixed labels |
|---|---:|---:|---:|---:|---:|
| Zenodo vs Mahdiyar | 1,315 | 1,334 | 1,339 | 1,277 | **38** |
| Zenodo vs euwars Persian section | 2 | 2 | 2 | 2 | 0 |
| Zenodo vs Amir | 1 | 1 | 1 | 1 | 0 |
| Mahdiyar vs euwars Persian section | 321 | 328 | 325 | 315 | **6** |
| Mahdiyar vs Amir | 1 | 1 | 1 | 1 | 0 |
| euwars Persian section vs Amir | 0 | 0 | 0 | 0 | 0 |

### 5.3 Content-level overlap after removing mask placeholders

| Pair | Shared content keys | Rows in first | Rows in second | Same single label | Conflicting / mixed labels |
|---|---:|---:|---:|---:|---:|
| Zenodo core vs Mahdiyar core | **4,122** | **4,295** (99.3% of Zenodo) | **4,313** (45.6% of Mahdiyar) | 4,028 | **94** |
| Zenodo core vs euwars Persian core | 8 | 11 | 11 | 6 | **2** |
| Mahdiyar core vs euwars Persian core | 723 | 744 | 730 | 709 | **14** |

The Zenodo ↔ Mahdiyar content overlap is decisive: Mahdiyar cannot be treated as an independent second Persian dataset. Its data effectively subsumes almost all of Zenodo while changing masks and introducing label conflicts and placeholder-only rows.

### 5.4 Cross-source near-duplicate pairs

Near-duplicate pairs were computed among the three message sources with more than a handful of rows (Amir is too small to add pairs):

| Pair | Near-duplicate pairs | Conflicting-label pairs |
|---|---:|---:|
| Mahdiyar vs Zenodo | 2,087 | 59 |
| euwars Persian section vs Mahdiyar | 331 | 29 |
| euwars Persian section vs Zenodo | 2 | 1 |
| **Total** | **2,420** | **89** |

Because pairs are counted on distinct normalized keys and users may share templates/boilerplate, these counts are approximate indicators of template-level reuse rather than exact unique-message counts.

---

## 6. Label consistency and potential misclassification

No malformed label values were found, but **label consistency is not clean** in any message source:

- **Zenodo:** 1 normalized duplicate group (2 rows: clinic survey message, ham & spam) and 14 near-duplicate conflict pairs (similar pharmacy/discount messages labeled both ways).
- **Mahdiyar:** 3 normalized conflict groups (11 rows), including 6 placeholder-only copies of `[LINK_REMOVED]` (5 spam, 1 ham), 3 copies of the balance-expiry notification (1 spam, 2 ham), and the clinic survey message (1 each); 3 near-conflict pairs.
- **euwars Persian section:** 4 normalized conflict groups (9 rows) covering bank/telecom self-notifications (Saman bank withdrawal, Irancell SIM registration, Meg weekly package volume, balance-expiry message); 3 near-conflict pairs.
- **Across Zenodo and Mahdiyar:** 94 content-level conflict keys and 38 exact-normalized conflict keys, including health/announcement, Snapp driver, bank/birthday, and promotional messages whose labels flip between sources.
- **Across euwars and Mahdiyar:** 14 content-level conflict keys (6 exact-normalized), plus 29 conflicting near pairs.
- **Across euwars and Zenodo:** 2 content-level conflict keys, 1 conflicting near pair.

Representative conflict types (full texts and row IDs stay in the local-only `audit_summary.json`; SMS fragments are not included in this report):

| Message type | Labels observed | Interpretation |
|---|---|---|
| Clinic survey / promotional message | ham and spam in Zenodo; ham/spam in Mahdiyar | Straddles legitimate notification vs advertising; annotators disagreed within the same source |
| Placeholder-only message (`[LINK_REMOVED]`) | 5 spam + 1 ham (Mahdiyar) | Contentless; label cannot be justified from text |
| Balance-expiry / call-charge notification | 1 spam + 2 ham (Mahdiyar); 1 spam + 2 ham (euwars) | Telecom/service notification with inconsistent labels |
| Saman bank card-purchase withdrawal alert | 1 ham + 1 spam (euwars) | Transactional alert vs spam ambiguity |
| Promotional/credit message | spam (Zenodo) vs ham (Mahdiyar) | Promotional/credit message with different source labeling policy |
| Snapp driver/trip notification | spam (Zenodo) vs ham (Mahdiyar) | Legitimate service notification vs spam ambiguity |
| Administrative announcement | ham (Zenodo) vs spam (Mahdiyar) | Administrative announcement disagreement |

**Assessment.** These are genuine annotation-policy and label-noise problems, not just formatting differences. Without a gold standard, the audit cannot declare one source "correct"; conflicting items should be quarantined or adjudicated explicitly. Plausible causes include manual/crowd labeling guidelines differing on service notifications, ads, and transactional messages; mixing user-reported messages with automated normalization; and loss of context after masking (especially for placeholder-only rows).

**Modeling consequences (for the later phase after approval):**

- Split into train/test only **after grouping normalized duplicates and near-duplicate clusters**; otherwise the same message or template appears on both sides and inflates metrics.
- Keep a provenance column for every row; log every quarantine/removal rather than silently deleting.
- Placeholders may be spurious shortcuts: after masking, spam/ham differences may partly reflect which messages were normalized/masked rather than genuine language. Evaluate on unmasked/realistic inputs if possible.
- Contentless rows (Zenodo 6; Mahdiyar 36 including 2 empty) cannot be meaningfully classified and should be flagged/excluded with IDs in a decision log.

---

## 7. Masking, feature preservation and formatting details

### 7.1 URL / phone / numeric preservation check

The audit normalization kept digits and alphanumeric tokens, and raw snapshots were untouched. However, the raw sources themselves contain almost no literal URLs or numeric/phone values:

| Dataset | Rows with any digit | Rows with 4+ digits | Rows with literal `http`/`www` | Rows with any mask/placeholder |
|---|---:|---:|---:|---:|
| Zenodo | 7 | 3 | 0 | 3,193 (73.8%) |
| Mahdiyar | 0 | 0 | 0 | 7,717 (81.5%) |
| euwars Persian section | 0 | 0 | 0 | 0 |
| Amir | 0 | 0 | 0 | 0 |

- Zenodo already replaced phone numbers (`&phone` 417 rows), links (`&link` 1,545 rows), numbers (`&number` 2,299 rows), names, dates, times, English and emojis with tokens.
- Mahdiyar's `TextNormalizer.cs` replaces all digit runs with `[RANDOM_NUMBER]`, phones with `[MASKED_NUMBER]`, links with `[LINK_REMOVED]`, dates/times/USSD/English with placeholders, and removes emoji before storing `data.json`.
- euwars and Amir files contain no digits, URLs or punctuation (euwars README/data appears pre-stripped; Amir README states punctuation was omitted/truncated).
- Conclusion: **URLs, phone numbers and numeric patterns cannot be learned from these raw sources because they were already removed or masked by the creators.** The audit did not delete them; gaps are original-data limitations. Any later preprocessing must preserve numeric/URL tokens if new unmasked sources are added, and must document that current data support only placeholder-level patterns.

### 7.2 Character/format quality summary

| Dataset | Diacritics rows | Tatweel rows | ZWNJ rows | U+FFFD rows | CRLF rows | Newline rows | Leading/trailing whitespace | Multiple spaces | Arabic yeh / kaf rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zenodo | 91 | 8 | 1,050 | 2 | 2,929 | 2,931 | 0 | 401 | 474 / 228 |
| Mahdiyar | 232 | 28 | 0 | 29 | 0 | 0 | 1 | 0 | 0 / 0 |
| euwars Persian section | 10 | 8 | 1 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |
| Amir | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |

- Zenodo uses mixed CRLF/newline formatting; Mahdiyar has 29 replacement characters; euwars has a corrupted `ø` spam row (line 5338). The comparison normalization handles letter variants, digits, diacritics, tatweel, ZWNJ and whitespace, but none of this is applied back to raw files without a future documented pipeline.
- Script after placeholder removal:
  - Zenodo: 4,308 Persian-only, 10 Persian+Latin, 6 no letters.
  - Mahdiyar: 9,433 Persian-only, 36 no letters.
  - euwars Persian section: 733 Persian-only, 362 Persian+Latin, 76 Latin-only.
  - Amir: 13 Persian-only.

---

## 8. License and legal assessment

| Source | License / terms found | Can combine or redistribute? | Required action |
|---|---|---|---|
| Zenodo PSSC v0.3 | Metadata `license: None`; `access_right: open`; no license file/text in record. Authors: Salari & Shayegan. | **Not established.** Open access does not grant reuse/redistribution rights. | Request explicit license/written permission from authors (or ask Zenodo record owner to add a license); cite DOI `10.5281/zenodo.7832188` and the associated paper/conference record (Civilica doc 1670746). Until clarified, do not publish raw messages or assume redistribution rights. |
| Mahdiyar | No `LICENSE` anywhere; README says "collected for research purposes"; Google Form "Data offer" only. | **No.** "Research purposes" is not a formal license, and combining with Zenodo/euwars would require rights from all rightsholders. | Contact author for explicit license/permission; also remove/avoid publishing the sensitive `Trainer/probes.json`; do not use as independent duplicate source. |
| euwars/SMS | No `LICENSE`; no terms in README. | **No.** Default copyright applies; no permission to reuse/redistribute/combine. | Exclude; if ever reconsidered, request permission and re-audit. |
| AmirLavasani/SpamDetection | MIT License, © 2018 AmirLavasani. | MIT permits reuse/modification/redistribution with copyright + license notice. Data utility is the blocker, not the license. | Attribution required; not included due to 13 rows only. |
| Semnan lexicon | MIT License, © 2020 Amir Shokri; Kaggle DOI `10.34740/kaggle/dsv/1802570`. | Reuse permitted with MIT notice; it is a lexicon, not messages. | Attribute if used as optional auxiliary feature; do not count as dataset records. |
| masoudjawnf / sanaz-all repos | MIT Licenses (© 2025 masoud / © 2025 Sanaz). | Code/CSV in repos are MIT-licensed, but data derive from English UCI SMS collection, which has its own attribution/citation expectations. | Excluded — not Persian; if ever referenced, preserve UCI attribution. |

**Combining conclusion.** Combining Zenodo + Mahdiyar + euwars into one "combined Persian SMS dataset" is **not legally supported as-is**: all three lack an explicit reuse license, and two of them are substantially English or duplicated. Even with MIT code repos, MIT does not grant rights to unrelated third-party data such as UCI or to messages drawn from those unlicensed sources. A legally defensible combined dataset would require explicit compatible permission for each included source and a provenance log. For coursework, requesting author permission and relying primarily on a licensed/permitted Zenodo PSSC (with attribution and no public redistribution of raw sensitive texts) is the safest path.

**Privacy/ethics.** These are real SMS messages and can contain personal data. Zenodo deliberately removed 65 older messages for privacy; euwars contains real user messages; Mahdiyar's repo includes sensitive `probes.json` examples. Keep `dataset_audit/raw/` and any future data extracts private/restricted, do not commit them to a public repository, avoid quoting full messages with identifiable card/phone/account values, and follow institutional data-ethics guidance.

---

## 9. Final inclusion recommendation

| Source | Recommendation | Key reasons / conditions |
|---|---|---|
| **Zenodo PSSC v0.3** (correct record 7832188) | **INCLUDE — conditional primary dataset** | Only credible balanced Persian message corpus (4,324 rows; 2,193 ham / 2,131 spam; 0 invalid labels; 0 raw duplicates). Conditions: obtain written license/permission; preserve provenance; deduplicate with logged decisions; quarantine 1 conflicting duplicate group (2 rows); flag 6 contentless rows; accept that URLs/phones/digits are masked and cannot support those feature types. Cite DOI. |
| **MahdiyarGHD/sms-spam-dataset** | **HOLD / EXCLUDE as independent source** | 9,469 rows but ~99% of Zenodo rows are content-overlapped; 94 content-level label conflicts; no license; 81.5% masked rows; 0 digits; 36 contentless incl. 2 empty; heavy spam imbalance (70.4%). Only conditionally usable after license, dedup, conflict adjudication, and contentless handling — not as an independent validation set. |
| **euwars/SMS** | **EXCLUDE** | 81.3% English UCI prefix; only 1,171 Persian-section rows; 76 no Persian script; 1 corrupted row; README format mismatch; 4 internal conflict groups; heavy overlap with Mahdiyar; no license. |
| **AmirLavasani/SpamDetection** | **EXCLUDE** | Only 13 actual messages (5 spam / 8 ham) despite >8,000 claim; no more data in history; too small to train/evaluate; unverifiable claims. |
| **Semnan persian-sms-spam-word** | **EXCLUDE as message dataset; optional lexicon** | 363 unique spam terms/phrases, not labeled messages; duplicates/whitespace; MIT attribution; risk of feature leakage if used later. |
| **masoudjawnf / sanaz-all Spam Message Classifier** | **EXCLUDE** | 0 Persian characters; English UCI data already in project; test unlabeled; predictions not ground truth; duplicate repos. |

**Recommended immediate next steps (awaiting user approval before ML work):**

1. Request explicit license/permission for Zenodo PSSC v0.3 from the record authors; document the response. Consider asking them to add a standard license (e.g., CC BY 4.0/CC0) to Zenodo.
2. If pursuing Mahdiyar for extra rows, request license and adjudicate the duplicate/conflict manifest; otherwise leave it out entirely.
3. Finalize a data-freeze manifest that records for each row its source ID and duplicate/near-duplicate group, and whether it is kept, quarantined, or flagged — never silently delete.
4. Only after that, build grouped train/test splits (group by normalized-key and near-duplicate clusters) and train any models.

No model was trained and no dataset rows were modified or removed during the audit phase. The subsequent modelling step is documented under "Post-audit update" below and in the project `README.md`.

---

## 10. Reproducibility and artifact inventory

**Audit artifacts under `dataset_audit/`:**

- `audit.py` — stdlib-only reproducible audit script (reads raw snapshots read-only and writes `audit_summary.json`).
- `audit_summary.json` — generated locally and ignored by Git because it contains SMS snippets; holds machine-readable counts, examples, conflict lists, overlap matrices and file hashes.
- `AUDIT_REPORT.md` — this report.
- `raw/` — untouched local snapshots only; excluded by `.gitignore` and not part of the public repository:
- `raw/zenodo_7832188/` — `PSSCv0.3.sqlite3`, `README.md`, `source_metadata.json`.
- `raw/mahdiyarghd_sms_spam_dataset/` — `data.json`, `SOURCE.json`, `Normalizer/`, `Trainer/`, README.
- `raw/euwars_sms/` — `Archive.txt`, `README.md`, `SOURCE.json`.
- `raw/amirlavasani_spamdetection/` — `data/spam_norm.txt`, `data/not_spam_norm.txt`, scripts, `LICENSE`, `SOURCE.json`.
- `raw/semnan_persian_sms_spam_word/` — `spam-words.txt`, `spam-words.json`, `LICENSE`, `README.md`, `SOURCE.json`.
- `raw/masoudjawnf_spam_message_classifier/` — `train.csv`, `test.csv`, `output.csv`, code, `LICENSE`, `SOURCE.json`.
- `raw/sanaz_all_spam_message_classifier/` — same data files, code, `LICENSE`, `SOURCE.json`.

**Reproduce the summary:**

```bash
.venv/bin/python dataset_audit/audit.py
```

The audit ran in about 22–23 seconds and printed the same headline counts summarized here.

**Key raw-file SHA-256 checksums** (also in `SOURCE.json` / `audit_summary.json`):

| File | SHA-256 |
|---|---|
| Zenodo `PSSCv0.3.sqlite3` | `aee2d102dd56b247392c59def334cd01b3ceea3e6f3586257796726c956ea48f` |
| Zenodo `README.md` | `1a0735da7acd62c4a9f15dbaf096515d7cf047360d00bca4d399531b4f1ce9db` |
| Mahdiyar `data.json` | `11aa2aa1b1f1fc6ebac4d852a61d5aba3173b370cc1aca5730e66cbbaee88b74` |
| euwars `Archive.txt` | `8301b8cd8135425fc642e4b741f7119db085169d700dfe3b813f0fdb66740fb0` |
| Amir `data/spam_norm.txt` | `22c3f2dea47b3eaec941e745bee2a5c242bc9ace45fe51822e48cb08e87783ac` |
| Amir `data/not_spam_norm.txt` | `8fa4c61726fbc6ac23648878bdeb01364eca7137861cf7cfd23608d566e8886f` |
| Semnan `spam-words.txt` | `aeaa374ec23023edf869352969b3b70b32a9b1947f7274555090ef431e2d23a7` |
| Semnan `spam-words.json` | `cc589405558309ca3937c106917f2f67e60de8526ea208764bbcd437181b8580` |
| Classifier repos `train.csv` | `df0aecc4c78c3d12b6bbc4cd7f92680b222a7e0f3a37a69a8fc6e07060d751c7` |
| Classifier repos `test.csv` | `e2e5683e2b1af65e6b920e7c3fac7d6442877c5a8001eb4f26a3d278bcdf292f` |
| Classifier repos `output.csv` | `ce8daae331fd203ad736070394c49e3b16d191d1012113db0ca6d3fab9fb58f6` |

Zenodo API additionally reports MD5 checksums for the two record files: `PSSCv0.3.sqlite3` = `bd7f112cff47d5930085336276cd1aa7`, `README.md` = `8d83069617cc470a6ae405bc55ae97a5`. The snapshot matches those API-provided sizes/checksums.

**Unmodified project data:** the pre-existing `dataset/SMSSpamCollection` and `sms+spam+collection.zip` were not modified or deleted by this audit. All audit outputs remain untracked under `dataset_audit/`.

**Limitations of this audit:**

- Zenodo URL mismatch was resolved by author/title/record search; if the instructor requires literal record 10091247, that record is unrelated and contains no Persian SMS data.
- Near-duplicate detection uses approximate blocking and Jaccard threshold ≥ 0.80; counts are candidate pairs, not exhaustive edit-distance clusters.
- Content-level overlap after placeholder removal can over-match very short/placeholder-heavy texts; treated as approximate overlap evidence.
- GitHub search is not exhaustive (and rate limits affected some queries); only inspected sources are reported.
- Repository snapshots are point-in-time (Zenodo modified 2025-11-08; Mahdiyar commit 2026-12-24) and may change later.

---

## 11. Post-audit update: preparation and Persian baseline models

Following the completed audit, the conditionally recommended **Zenodo PSSC v0.3** corpus was used on its own; Mahdiyar, euwars, Amir, Semnan and the English classifier repositories were **not** merged.  Raw snapshots remain untouched.  The license caveat (no explicit license declared on Zenodo) is still unresolved and limits this work to local academic analysis pending author permission.

**Preparation** (`dataset_audit/prepare_persian.py` → `dataset/persian/`):

| Raw rows | Modelling rows | Excluded normalized duplicates | Quarantined contentless | Quarantined exact label conflict | Quarantined near-conflict cluster rows |
|---:|---:|---:|---:|---:|---:|
| 4,324 | 4,173 (ham 2,143 / spam 2,030) | 120 | 6 | 2 | 23 |

All 4,324 rows are logged with status and reason in `dataset/persian/row_manifest.csv` (no silent dropping).  Near-duplicate clusters and normalized keys were kept wholly inside one split: `StratifiedGroupKFold(n_splits=5, random_state=42)`, fold 0 as test → train 3,338 (ham 1,714 / spam 1,624), test 835 (ham 429 / spam 406); 3,949 groups, zero group or duplicate-key overlap between splits.

**Model results on the fixed grouped test split** (`persian_spam.py` → `results/`):

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes + word counts | 0.9281 | 0.9139 | 0.9409 | 0.9272 |
| Linear SVC + word 1–2 gram TF-IDF | 0.9521 | 0.9463 | 0.9557 | 0.9510 |
| **Linear SVC + char_wb 2–5 gram TF-IDF (selected)** | **0.9545** | **0.9532** | **0.9532** | **0.9532** |

Selected model confusion matrix: 410 true ham, 19 ham→spam, 19 spam→ham, 387 true spam (38 errors / 835 test rows).  Regularization `C=1.0` was selected by 5-fold grouped CV on the training split only.  Outputs: `results/persian_metrics.json`, `results/persian_model_comparison.csv`, `results/persian_test_predictions.csv`, `results/persian_confusion_matrix.png`; usage and model details are documented in the project `README.md`.

**Remaining limits:** the source masks remove real URLs, phone numbers and digits, so the model learns placeholder patterns rather than numeric/URL structure; some service/bank notification boundaries remain ambiguous; and written data permission is still required before any public redistribution or publication.

A beginner-friendly illustrated walkthrough of the whole project (with flow diagrams, a worked example and a glossary) is available at [`docs/ARTICLE.md`](../docs/ARTICLE.md). Technical usage and results are in [`README.md`](../README.md) (Persian) and [`README.en.md`](../README.en.md) (English), with the review record in [`FINAL_AUDIT_REPORT.md`](../FINAL_AUDIT_REPORT.md). Raw snapshots, derived CSV files and results are local-only and excluded by `.gitignore`.
