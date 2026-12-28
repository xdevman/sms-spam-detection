# How This Persian SMS Spam Detector Works

*A beginner-friendly guide to the project — from a raw text message to a `ham` or `spam` prediction.*

---

## The short version

This project teaches a computer to read a **Persian SMS message** and decide whether it is:

- **ham** — a normal, wanted message, or
- **spam** — an unwanted advertisement, scam or annoying promotional message.

To do that, the project has three main jobs:

1. **Audit** several candidate datasets and choose a trustworthy Persian SMS corpus.
2. **Prepare** that corpus carefully: clean the text, log every row decision, remove duplication, and build a fair train/test split.
3. **Train and compare** simple text-classification models, then use the best one to classify new messages.

The final model is a **Linear Support Vector Classifier (Linear SVC)** using character n-gram TF-IDF features. On the fixed grouped test set it gets **95.45% accuracy** and **0.9532 spam F1-score**.

> **Important note:** The selected dataset (Zenodo PSSC v0.3) has no explicit license yet. This project is for local academic work pending permission from the authors. Raw messages are real SMS content and must not be redistributed publicly.

---

## 1. The problem in plain words

Imagine you receive hundreds of SMS messages. Some are from friends: *"I'll be home at 8."* Some are from services: *"Your internet package is active."* Some are promotions: *"Congratulations! You won a prize — click here."*

A spam filter learns patterns that separate these groups. It does **not** need to "understand" Persian like a human. It notices statistical clues:

- Words such as `رایگان` (free), `جایزه` (prize), `برنده` (winner), `تخفیف` (discount) or `ویژه` (special) often appear in spam.
- Words such as `سلام` (hello), `مامان` (mom) or `شب` (night) often appear in normal chats.
- Character combinations inside Persian words can also be informative, especially because Persian can be written with different letter forms.

The model learns a weight for each clue. At prediction time, it adds up the clues in the message and compares the total with a decision boundary.

---

## 2. Which data did we use, and why?

We audited six candidate sources. The full details are in
[`dataset_audit/AUDIT_REPORT.md`](../dataset_audit/AUDIT_REPORT.md). The short story:

| Source | What it really contains | Decision |
|---|---|---|
| **Zenodo PSSC v0.3** | 4,324 Persian SMS messages (2,193 ham / 2,131 spam) | **Used — conditional on license permission** |
| MahdiyarGHD/sms-spam-dataset | 9,469 rows, but 99.3% of Zenodo rows appear inside it after mask removal; many conflicting labels | Not used as an independent corpus |
| euwars/SMS | 6,258 rows, but the first 5,087 are English UCI data; only 1,171 rows are in the Persian section | Excluded |
| AmirLavasani/SpamDetection | README claims thousands of messages; only 13 rows exist | Excluded |
| Semnan persian-sms-spam-word | A list of 363 spam words/phrases, not messages | Not a message corpus |
| Spam Message Classifier repos (2) | English UCI data, 0 Persian characters | Excluded |

Two corrections are worth remembering:

- The Zenodo URL `records/10091247` from the assignment is wrong. It points to an unrelated bird study. The Persian SMS dataset is **record 7832188** (PSSC v0.3), DOI `10.5281/zenodo.7832188`.
- The actual database has **4,324 rows**, not 4,389. The README changelog says 65 older rows were removed for privacy.

### What is tricky about this dataset?

Most phone numbers, links, names, dates and digits were replaced by **masks** before the dataset was published. Examples:

- `&number` → a number was here
- `&link` → a link was here
- `&phone` → a phone number was here
- `&name` → a name was here

So the raw data contains **0 real `http`/`www` URLs** and only **7 rows with any digit**. This means the model cannot really learn to recognise URLs or phone numbers — those details are already hidden. It can only learn where mask tokens and words appear.

---

## 3. The whole project as a flow diagram

```mermaid
flowchart TD
    A["1. Raw PSSC v0.3 SQLite<br/>4,324 SMS"] --> B["2. Audit and choose source"]
    B --> C["3. Prepare: normalize text,<br/>group duplicates, log every row"]
    C --> D{"Row manifest<br/>decision"}
    D -->|"clean and unique"| E["4. Modelling rows<br/>4,173 (ham 2,143 / spam 2,030)"]
    D -->|"duplicate, contentless<br/>or label conflict"| F["Logged as excluded or<br/>quarantined (151 rows)"]
    E --> G["5. Group near-duplicates<br/>3,949 groups"]
    G --> H["6. Grouped stratified split"]
    H --> I["Train<br/>3,338 rows"]
    H --> J["Test<br/>835 rows"]
    I --> K["7. Vectorize words/chars<br/>and train models"]
    J --> L["8. Evaluate on unseen test"]
    K --> L
    L --> M["9. Predict a new Persian SMS<br/>ham or spam"]
```

If your Markdown viewer does not render Mermaid diagrams, here is the same idea as plain text:

```text
Raw Zenodo PSSC v0.3 SQLite (4,324 rows)
                 |
                 v
        Audit and choose this corpus
                 |
                 v
   Prepare text + manifest + grouping
          /                 \
         /                   \
  Clean rows (4,173)     Logged as duplicate / contentless /
         |               label-conflict (151 rows; not silently dropped)
         v
  Group near-duplicates (3,949 groups)
                 |
                 v
  Grouped stratified split (80% / 20%)
          /                 \
         v                   v
  Train (3,338)          Test (835)
         |                   |
         v                   |
  Fit vectorizer + model    |
         \                  /
          v                v
        Evaluate on fixed test set
                 |
                 v
  New SMS -> same normalization -> same vectorizer -> model -> ham / spam
```

---

## 4. Step 1 — Audit before trusting the data

A dataset can claim "8,000 messages" in its README while the repository only contains 13. That happened with one of the candidates. So the audit checked the **actual files**:

- real row counts,
- ham/spam distribution,
- duplicates and near-duplicates,
- missing, empty or contentless rows,
- conflicting labels for the same text,
- overlap with other sources,
- masks and formatting problems,
- license terms.

The audit is scripted in [`dataset_audit/audit.py`](../dataset_audit/audit.py), with the written report in
[`dataset_audit/AUDIT_REPORT.md`](../dataset_audit/AUDIT_REPORT.md). Running the script writes a local `dataset_audit/audit_summary.json`; it is not committed because it contains example SMS snippets.

For the chosen Zenodo dataset, the audit found 4,324 rows: 2,193 ham and 2,131 spam. The classes are almost balanced, which is convenient for training and evaluation.

---

## 5. Step 2 — Prepare the data without cheating or hiding decisions

The preparation script is [`dataset_audit/prepare_persian.py`](../dataset_audit/prepare_persian.py). It reads the raw SQLite snapshot in read-only mode and writes derived files to `dataset/persian/`. The raw snapshot is never changed.

### 5.1 Normalize the text

Persian text can be written in slightly different ways. For example:

- Arabic `ي` and `ك` versus Persian `ی` and `ک`
- Persian digits `۰۱۲۳` versus ASCII `0123`
- optional diacritics and tatweel (stretching characters)
- zero-width non-joiner (ZWNJ) used inside words
- punctuation and extra spaces

Normalization makes equivalent messages look the same to the model. The steps are:

1. Apply Unicode NFKC normalization.
2. Unify Arabic/Persian letter variants.
3. Convert Persian/Arabic digits to ASCII digits and keep them.
4. Remove diacritics, tatweel, bidi marks and BOM.
5. Replace ZWNJ/ZWJ with a space.
6. Map masks to explicit tokens: `&number → numbermask`, `&link → linkmask`, and so on.
7. Convert punctuation/symbols to spaces, lowercase Latin letters, collapse whitespace.

**A synthetic example before and after normalization:**

| Stage | Text |
|---|---|
| Input | `سلام! شماره &number و لینک &link برای خرید ۱۲۳ تومان` |
| Normalized | `سلام شماره numbermask و لینک linkmask برای خرید 123 تومان` |

Normalization converts the Persian digits to ASCII and turns mask placeholders into explicit tokens instead of throwing them away. The example is made up for illustration, not copied from the dataset.

### 5.2 Decide what to do with problem rows

The project does **not** silently delete rows. Every one of the 4,324 raw rows gets a status in `dataset/persian/row_manifest.csv`:

| Status | Rows | Why? |
|---|---:|---|
| `modelling` | **4,173** | Clean, unique rows used for training and testing |
| `excluded_duplicate` | 120 | Same normalized text as an earlier row |
| `quarantined_contentless` | 6 | After removing masks, nothing is left (for example, only `&name &phone`) |
| `quarantined_label_conflict` | 2 | Same text appears once as ham and once as spam |
| `quarantined_near_conflict` | 23 | A near-duplicate cluster contains both ham and spam labels |

The remaining 4,173 modelling rows are **2,143 ham** and **2,030 spam**.

---

## 6. Step 3 — Split the data without leakage

This is one of the most important ideas in the project.

A machine-learning model must be tested on messages it has **never seen**. If the same message (or a near-copy) appears in both the training and test sets, the model can memorise it and look smarter than it really is. That is called **data leakage**.

Here is the simple picture:

```text
Bad (random) split:
  Train: "Congratulations! You won a free prize..."  (spam)
  Test:  "Congratulations! You won a free prize..."  (spam)  <-- same message leaked!

Good (grouped) split:
  Group g0123 contains this message and its near-copies.
  The whole group goes to Train OR to Test, never both.
```

The project:

1. Removes exact normalized duplicates from the modelling set.
2. Finds **near-duplicates** using character 3-gram Jaccard similarity ≥ 0.80. In simple terms: if two messages share at least 80% of their small character chunks, they are treated as near-copies.
3. Puts each near-duplicate cluster into a single group.
4. Uses `StratifiedGroupKFold` with 5 folds and `random_state=42`, keeping fold 0 as the test set. "Stratified" means the ham/spam ratio stays similar in both parts.

The result:

| Split | Total rows | Ham | Spam |
|---|---:|---:|---:|
| Train | 3,338 | 1,714 | 1,624 |
| Test | 835 | 429 | 406 |

There are **3,949 groups**, including 158 groups containing more than one near-duplicate row. Train and test share **zero groups** and **zero normalized duplicate keys**. That makes the evaluation much more honest.

---

## 7. Step 4 — Turn text into numbers

Models cannot add up words directly; they need numbers. Two feature representations were compared:

### Word counts (baseline)

Each message becomes a row of counts for every word in the training vocabulary. A message like:

```text
تبریک شما برنده جایزه ویژه شدید
```

contributes counts for `تبریک`, `شما`, `برنده`, `جایزه`, `ویژه`, `شدید`. Words that appear often in spam get spam-positive weights; words common in ham get ham-positive weights.

### Character n-grams (selected model)

Instead of complete words, the selected model looks at short character chunks (2 to 5 characters) inside words, using `char_wb` TF-IDF. Why? Persian words can have suffixes, prefixes, ZWNJ spacing differences and spelling variants. Character chunks can still recognise related forms even when the whole word differs slightly.

**TF-IDF** means a chunk gets a higher weight if it is frequent in one message but rare across all messages; very common chunks count less.

The vectorizer is fitted **only on the training data**. The test set is transformed with that same fitted vocabulary. This keeps the test set truly unseen.

---

## 8. Step 5 — The two models

| Model | Simple explanation |
|---|---|
| **Multinomial Naive Bayes** | A probability-based baseline. It estimates how common each class is and how often each word appears in each class. It adds probabilities (in log space) for the words in a message. It assumes words are independent — a simplification, but a strong and fast baseline. |
| **Linear SVC** | Draws a straight decision boundary in the numeric feature space. Each feature has a weight; the model computes a score. Positive score → spam; negative score → ham. It uses TF-IDF features and `class_weight="balanced"` to treat both classes fairly. |

The Linear SVC uses `C`, a regularisation setting that controls how strictly it fits the training data. The project tries `C = 0.25, 0.5, 1.0, 2.0` with **grouped cross-validation on the training split only** and picks `C = 1.0`. The test set is not consulted for that choice.

> The decision score is **not a probability**. A score of `+1.082` means "leaning spam"; a score of `-1.779` means "leaning ham". Only the sign decides the predicted label.

---

## 9. Step 6 — Results on the unseen test set

| Model | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes + word counts | 0.9281 | 0.9139 | 0.9409 | 0.9272 |
| Linear SVC + word 1–2 gram TF-IDF | 0.9521 | 0.9463 | 0.9557 | 0.9510 |
| **Linear SVC + char 2–5 gram TF-IDF (selected)** | **0.9545** | **0.9532** | **0.9532** | **0.9532** |

The selected model's confusion matrix on 835 test messages:

|  | Predicted ham | Predicted spam |
|---|---:|---:|
| **Actual ham** | 410 | 19 |
| **Actual spam** | 19 | 387 |

It made **38 mistakes out of 835**:

- 19 normal messages were wrongly marked as spam (false positives).
- 19 spam messages were missed and marked as ham (false negatives).

### What do the metrics mean?

- **Accuracy:** 797 of 835 messages were classified correctly.
- **Precision (spam):** when the model says "spam", it is right about 95.3% of the time.
- **Recall (spam):** the model catches about 95.3% of all actual spam messages.
- **F1 (spam):** the harmonic mean of precision and recall — a single balanced score.

Why is accuracy close to F1 here? Because the test set is nearly balanced (429 ham / 406 spam) and the model makes the same number of false positives and false negatives.

### Example mistakes from the test set

Some typical errors are:

- A **legitimate order notification** from a delivery/shopping app predicted as spam.
- A **bank or telecom promotion** predicted as ham because its wording looks like a normal service notification.
- A message with **heavy masking** where the helpful details (number, link, name) are gone.

This is not surprising: many service messages and promotional messages share similar polite, formal Persian wording. Even humans sometimes disagree about whether a bank notification is "useful" or "spam". The audit found that some messages appear with different labels in different datasets for exactly this reason.

---

## 10. A complete, simple example

Let's follow a new message through the whole pipeline. These examples are only demonstration inputs — they are **not** added to the dataset.

### Example 1: a likely spam message

```text
Input:
تبریک! شما برنده جایزه ویژه شدید، برای دریافت جایزه کلیک کنید
```

1. **Normalize** (remove punctuation, unify letters, collapse spaces):

   ```text
   تبریک شما برنده جایزه ویژه شدید برای دریافت جایزه کلیک کنید
   ```

2. **Vectorize** using the training vocabulary and char n-grams.
3. **Model score:** `+1.082` (positive means spam side of the boundary).
4. **Prediction:** `spam`.

### Example 2: a normal message

```text
Input:
سلام مامان، شب میام خونه
```

1. **Normalize:**

   ```text
   سلام مامان شب میام خونه
   ```

2. **Vectorize** with the same fitted vectorizer.
3. **Model score:** `-1.779` (negative means ham side).
4. **Prediction:** `ham`.

### Example 3: a trickier message

```text
Input:
مشترک گرامی، بسته اینترنت شما با موفقیت فعال شد و تا ۳۰ روز اعتبار دارد.
```

1. **Normalize** (Persian digit `۳۰` becomes `30`):

   ```text
   مشترک گرامی بسته اینترنت شما با موفقیت فعال شد و تا 30 روز اعتبار دارد
   ```

2. **Model score:** `-1.152`.
3. **Prediction:** `ham`.

That last example shows why context matters: it starts with the formal phrase `مشترک گرامی` ("Dear subscriber") which can appear in both service notifications and spam, but the rest of the message reads like a normal service confirmation.

---

## 11. How to run everything

From the project root:

```bash
# 1. Build the prepared dataset and manifest from the raw snapshot
python dataset_audit/prepare_persian.py

# 2. Evaluate models and save results
python persian_spam.py --no-interactive

# 3. Try interactive prediction in Persian (type 'quit' to exit)
python persian_spam.py
```

Expected flow:

```text
dataset_audit/raw/zenodo_7832188/PSSCv0.3.sqlite3
        |
        |  prepare_persian.py (read-only)
        v
dataset/persian/modelling_rows.csv + row_manifest.csv + preparation_summary.json
        |
        |  persian_spam.py
        v
results/persian_metrics.json + model comparison + predictions + confusion matrix
```

The original English UCI beginner baseline in `main.py` is still available as a separate reference, but it is not used by the Persian pipeline.

---

## 12. What the files mean

Files under `dataset/persian/` and `results/` are generated locally and ignored by Git because they contain SMS content or model outputs.

| Path | What it does |
|---|---|
| `dataset_audit/audit.py` | Checks every candidate raw source and builds the local `audit_summary.json` |
| `dataset_audit/AUDIT_REPORT.md` | Full written audit report with evidence and recommendations |
| `dataset_audit/prepare_persian.py` | Normalizes PSSC v0.3, logs row decisions, groups near-duplicates and creates the fixed split |
| `dataset/persian/row_manifest.csv` | Every raw row with its status and reason (nothing silent) |
| `dataset/persian/modelling_rows.csv` | The 4,173 rows used for modelling, with `raw_text`, `model_text`, `group_id` and `split` |
| `persian_spam.py` | Vectorizes, trains the models, evaluates, plots and predicts new messages |
| `results/persian_metrics.json` | Machine-readable metrics, CV results, confusion matrix and error IDs |
| `results/persian_confusion_matrix.png` | Picture of the selected model's confusion matrix |
| `tests/test_persian_pipeline.py` | Automated tests for normalization, split integrity and model evaluation |
| `README.md` | Persian project overview and technical summary |
| `README.en.md` | English project overview and technical summary |

---

## 13. Limits and what to be careful about

1. **No explicit license:** do not publish raw messages or derived CSVs until the authors grant permission. Keep the dataset local and restricted.
2. **Masks hide real features:** URLs, phone numbers and digits are mostly missing, so the model cannot learn genuine URL/phone patterns.
3. **Label noise:** some messages have conflicting labels in the source. The preparation step quarantines 25 such rows explicitly instead of hiding the problem.
4. **One fixed test split:** 835 test rows give a useful estimate, but results have some variance. The training CV F1 was around 0.9466, and the test F1 is 0.9532; both are consistent with a model in the mid-90% range. A larger repeated grouped evaluation would give tighter confidence intervals.
5. **Not a production filter:** a real SMS spam filter would need fresh, licensed data, probability calibration, privacy review and monitoring for changing spam patterns.

---

## 14. Mini glossary

| Term | Meaning here |
|---|---|
| **Ham** | A normal, non-spam SMS message |
| **Spam** | An unwanted promotional, scam or annoying SMS message |
| **Normalization** | Rewriting text into a standard form so equivalent variants compare equal |
| **Mask** | A placeholder such as `&link` or `&number` where real private data was removed |
| **Feature** | A number the model uses as input, such as a word count or TF-IDF value |
| **TF-IDF** | A weighting method that values informative/rare terms more than very common terms |
| **N-gram** | A sequence of n items; here 2–5 character chunks or 1–2 word chunks |
| **Grouped split** | A train/test split that keeps duplicates/near-duplicates on the same side |
| **Leakage** | Accidentally letting test information into training, making results look too good |
| **Precision** | Of messages predicted spam, the fraction that really are spam |
| **Recall** | Of all real spam messages, the fraction the model catches |
| **F1-score** | Harmonic mean of precision and recall |
| **Confusion matrix** | A 2×2 table of actual vs predicted labels |

---

*For the full audit evidence, see [`dataset_audit/AUDIT_REPORT.md`](../dataset_audit/AUDIT_REPORT.md). For exact commands and results, see [`README.md`](../README.md) (Persian) or [`README.en.md`](../README.en.md) (English).*
