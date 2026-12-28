#!/usr/bin/env python3
"""Audit the Persian SMS spam/ham datasets without modifying the raw files.

This script:
- reads the untouched snapshots under dataset_audit/raw/
- counts records, labels, duplicates, near-duplicates, overlaps and mask tokens
- writes the results to dataset_audit/audit_summary.json
- does NOT train any model and does NOT edit any source file
"""

import csv
import hashlib
import json
import re
import sqlite3
import statistics
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
PROJECT_DIR = BASE_DIR.parent
UCI_PATH = PROJECT_DIR / "dataset" / "SMSSpamCollection"
SUMMARY_PATH = BASE_DIR / "audit_summary.json"

NEAR_DUP_THRESHOLD = 0.80
NEAR_SHINGLE_SIZE = 3
NEAR_MAX_DF = 150
NEAR_RARE_K = 25

# ---------------------------------------------------------------------------
# Normalization used ONLY for comparison keys (raw files stay untouched)
# ---------------------------------------------------------------------------

LETTER_MAP = {
    "ي": "ی",  # Arabic yeh -> Persian yeh
    "ى": "ی",  # Alef maksura -> Persian yeh
    "ك": "ک",  # Arabic kaf -> Persian kaf
    "ة": "ه",  # Teh marbuta -> heh
    "أ": "ا",
    "إ": "ا",
    "ٱ": "ا",
    "آ": "ا",
    "ؤ": "و",
    "ئ": "ی",
}
DIGIT_MAP = {chr(0x06F0 + i): str(i) for i in range(10)}
DIGIT_MAP.update({chr(0x0660 + i): str(i) for i in range(10)})
CHAR_MAP = str.maketrans({**LETTER_MAP, **DIGIT_MAP})

# Diacritics, tatweel (kashida), Arabic letter mark, bidi marks, BOM.
DROP_CODEPOINTS = set(range(0x064B, 0x0660)) | {
    0x0670,
    0x0640,
    0x061C,
    0x200E,
    0x200F,
    0xFEFF,
}

NORMALIZATION_STEPS = [
    "1. Apply Unicode NFKC normalization.",
    "2. Unify Arabic/Persian letter variants: "
    + ", ".join(f"{k}->{v}" for k, v in LETTER_MAP.items())
    + ".",
    "3. Convert Persian and Arabic-Indic digits to ASCII digits 0-9.",
    "4. Remove Arabic diacritics (U+064B-U+065F), superscript alef (U+0670), "
    "tatweel (U+0640), Arabic letter mark, bidi marks and BOM.",
    "5. Replace ZWNJ (U+200C) and ZWJ (U+200D) with a space.",
    "6. Replace punctuation/symbols with spaces; keep all letters and digits "
    "(URLs, phone numbers and numeric patterns are not deleted by this step).",
    "7. Lowercase Latin letters.",
    "8. Collapse repeated whitespace and trim.",
]

ZENODO_MASK_RE = re.compile(
    r"&(?:number|link|english|emoji|phone|name|date|time)[A-Za-z_]*"
)
MAHDIYAR_PLACEHOLDERS = [
    "[RANDOM_NUMBER]",
    "[LINK_REMOVED]",
    "[MASKED_NUMBER]",
    "[DATE]",
    "[TIME]",
    "[ENGLISH]",
    "[USSD_REMOVED]",
    "[NAME]",
]
CANONICAL_MASKS = [
    "&number",
    "&link",
    "&english",
    "&emoji",
    "&phone",
    "&name",
    "&date",
    "&time",
    *MAHDIYAR_PLACEHOLDERS,
]


def normalize_text(text):
    """Build a comparison key. Raw text is never overwritten."""
    value = unicodedata.normalize("NFKC", str(text)).translate(CHAR_MAP)
    characters = []
    for character in value:
        codepoint = ord(character)
        if codepoint in DROP_CODEPOINTS:
            continue
        if character in "\u200c\u200d":
            characters.append(" ")
            continue
        # Keep letters and digits; turn all other characters into spaces.
        characters.append(character if character.isalnum() else " ")
    return " ".join("".join(characters).lower().split())


def strip_mask_tokens(text):
    """Remove dataset-specific mask placeholders (for content-level checks)."""
    value = ZENODO_MASK_RE.sub(" ", str(text))
    for placeholder in MAHDIYAR_PLACEHOLDERS:
        value = value.replace(placeholder, " ")
    return value


def content_key(text):
    """Comparison key after removing mask placeholders."""
    return normalize_text(strip_mask_tokens(text))


def has_real_content(text):
    """Return False for empty or placeholder-only messages."""
    return bool(content_key(text))


def brief(text, limit=120):
    """Short, digit-masked snippet for the report/JSON examples."""
    value = re.sub(r"\d+", "<NUM>", str(text))
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) > limit:
        value = value[: limit - 1] + "…"
    return value


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Loaders (read-only)
# ---------------------------------------------------------------------------


def load_zenodo():
    path = RAW_DIR / "zenodo_7832188" / "PSSCv0.3.sqlite3"
    if not path.exists():
        raise FileNotFoundError(f"Raw Zenodo snapshot not found: {path}")
    uri = f"file:{path.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    rows = []
    try:
        for row_id, raw_label, text in connection.execute(
            "SELECT id, label, text FROM SMS ORDER BY id"
        ):
            label = str(raw_label).strip().lower()
            rows.append(
                {
                    "id": f"zenodo:{row_id}",
                    "raw_label": raw_label,
                    "label": label,
                    "text": "" if text is None else str(text),
                }
            )
    finally:
        connection.close()
    return rows


def load_mahdiyar():
    path = RAW_DIR / "mahdiyarghd_sms_spam_dataset" / "data.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for index, item in enumerate(data, start=1):
        raw_label = item.get("Label")
        if raw_label == 1:
            label = "spam"
        elif raw_label == 0:
            label = "ham"
        else:
            label = "invalid"
        rows.append(
            {
                "id": f"mahdiyar:{index}",
                "raw_label": raw_label,
                "label": label,
                "text": "" if item.get("Text") is None else str(item.get("Text")),
            }
        )
    return rows


def load_euwars():
    path = RAW_DIR / "euwars_sms" / "Archive.txt"
    rows = []
    malformed = 0
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if "\t" not in line:
            malformed += 1
            continue
        raw_label, text = line.split("\t", 1)
        label = raw_label.strip().lower()
        rows.append(
            {
                "id": f"euwars:{line_number}",
                "line_number": line_number,
                "raw_label": raw_label,
                "label": label,
                "text": text,
            }
        )
    return rows, malformed


def load_amir():
    rows = []
    files = [("spam_norm.txt", "spam"), ("not_spam_norm.txt", "ham")]
    for filename, label in files:
        path = RAW_DIR / "amirlavasani_spamdetection" / "data" / filename
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if line.strip():
                rows.append(
                    {
                        "id": f"amir:{label}:{line_number}",
                        "raw_label": label,
                        "label": label,
                        "text": line.strip(),
                    }
                )
    return rows


def load_semnan():
    path = RAW_DIR / "semnan_persian_sms_spam_word"
    text_lines = [
        line.strip()
        for line in (path / "spam-words.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    payload = json.loads((path / "spam-words.json").read_text(encoding="utf-8"))
    json_entries = payload.get("spamWord", [])
    json_stripped = [entry.strip() for entry in json_entries]
    return {
        "txt_entries": len(text_lines),
        "txt_unique": len(set(text_lines)),
        "txt_duplicate_extra_entries": len(text_lines) - len(set(text_lines)),
        "txt_duplicate_terms": {
            term: count
            for term, count in Counter(text_lines).items()
            if count > 1
        },
        "json_entries": len(json_entries),
        "json_unique_raw": len(set(json_entries)),
        "json_unique_stripped": len(set(json_stripped)),
        "json_entries_with_outer_whitespace": sum(
            entry != entry.strip() for entry in json_entries
        ),
        "sets_equal_after_strip": set(text_lines) == set(json_stripped),
        "json_metadata_keys": list(payload.keys()),
    }


def load_classifier_repo(folder):
    path = RAW_DIR / folder

    def read_rows(filename, encoding):
        with open(path / filename, "r", encoding=encoding, newline="") as file:
            reader = list(csv.reader(file))
        return reader

    train_rows = read_rows("train.csv", "cp1252")
    test_rows = read_rows("test.csv", "cp1252")
    output_rows = read_rows("output.csv", "utf-8")

    train_data = [row for row in train_rows[1:] if row]
    test_data = [row for row in test_rows[1:] if row]
    output_data = [row for row in output_rows[1:] if row]

    train_labels = Counter(row[0].strip() for row in train_data if row)
    train_texts = [row[1].strip() for row in train_data if len(row) > 1]
    test_texts = [row[0].strip() for row in test_data if row]
    output_predictions = Counter(
        row[-1].strip() for row in output_data if len(row) > 1
    )
    persian_chars = re.compile(r"[\u0600-\u06FF]")
    all_train_text = " ".join(train_texts)

    return {
        "train_rows": len(train_data),
        "test_rows": len(test_data),
        "output_rows": len(output_data),
        "train_label_counts": dict(train_labels),
        "train_messages_with_persian_chars": sum(
            bool(persian_chars.search(text)) for text in train_texts
        ),
        "test_messages_with_persian_chars": sum(
            bool(persian_chars.search(text)) for text in test_texts
        ),
        "train_columns_in_header": train_rows[0] if train_rows else [],
        "test_columns_in_header": test_rows[0] if test_rows else [],
        "output_prediction_counts": dict(output_predictions),
        "train_has_replacement_char": "\ufffd" in all_train_text,
    }


def load_uci():
    """Read the existing project dataset (English UCI) for source comparison."""
    rows = []
    if not UCI_PATH.exists():
        return rows
    with open(UCI_PATH, "r", encoding="utf-8", newline="") as file:
        for line in file:
            line = line.rstrip("\n\r")
            if "\t" not in line:
                continue
            label, text = line.split("\t", 1)
            rows.append((label.strip().lower(), text))
    return rows


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def char_stats(texts):
    def count_re(pattern):
        regex = re.compile(pattern)
        return sum(bool(regex.search(text)) for text in texts)

    lengths = [len(text) for text in texts]
    return {
        "length_chars": {
            "min": min(lengths) if lengths else 0,
            "median": statistics.median(lengths) if lengths else 0,
            "mean": round(statistics.mean(lengths), 2) if lengths else 0,
            "max": max(lengths) if lengths else 0,
        },
        "empty_texts": sum(text.strip() == "" for text in texts),
        "contentless_after_mask_removal": sum(
            not has_real_content(text) for text in texts
        ),
        "with_any_digit": count_re(r"[0-9\u06F0-\u06F9\u0660-\u0669]"),
        "with_4plus_digits": count_re(
            r"[0-9\u06F0-\u06F9\u0660-\u0669]{4,}"
        ),
        "with_http_or_www": count_re(r"https?://|www\."),
        "with_url_like_domain": count_re(
            r"https?://|www\.|\.(?:com|ir|net|org)\b"
        ),
        "with_zwnj": count_re("\u200c"),
        "with_crlf": count_re(r"\r\n"),
        "with_newline": count_re(r"[\r\n]"),
        "with_leading_or_trailing_whitespace": sum(
            text != text.strip() for text in texts
        ),
        "with_multiple_spaces": count_re(r" {2,}"),
        "with_replacement_char_ufffd": count_re("\ufffd"),
        "with_c1_control_chars": sum(
            any(0x80 <= ord(char) <= 0x9F for char in text) for text in texts
        ),
        "with_arabic_yeh_u064a": count_re("\u064a"),
        "with_arabic_kaf_u0643": count_re("\u0643"),
        "with_persian_yeh_u06cc": count_re("\u06cc"),
        "with_persian_kaf_u06a9": count_re("\u06a9"),
        "with_persian_digits": count_re(r"[\u06F0-\u06F9]"),
        "with_arabic_indic_digits": count_re(r"[\u0660-\u0669]"),
        "with_diacritics": sum(
            any(0x064B <= ord(char) <= 0x065F or ord(char) == 0x0670 for char in text)
            for text in texts
        ),
        "with_tatweel": count_re("\u0640"),
        "with_emoji": sum(
            any(0x1F300 <= ord(char) <= 0x1FAFF for char in text)
            for text in texts
        ),
    }


def mask_stats(texts):
    occurrences = {}
    messages = {}
    for mask in CANONICAL_MASKS:
        occurrences[mask] = sum(text.count(mask) for text in texts)
        messages[mask] = sum(mask in text for text in texts)
    return {
        "rows_with_any_mask": sum(
            bool(ZENODO_MASK_RE.search(text))
            or any(mask in text for mask in MAHDIYAR_PLACEHOLDERS)
            for text in texts
        ),
        "occurrences": {k: v for k, v in occurrences.items() if v},
        "messages_containing": {k: v for k, v in messages.items() if v},
    }


def script_composition(texts, labels):
    """Classify messages by Persian/Latin letters after removing mask tokens."""
    categories = Counter()
    by_label = defaultdict(Counter)
    for text, label in zip(texts, labels):
        cleaned = strip_mask_tokens(text)
        persian = len(re.findall(r"[\u0600-\u06FF]", cleaned))
        latin = len(re.findall(r"[A-Za-z]", cleaned))
        if persian and latin:
            category = "persian_and_latin"
        elif persian:
            category = "persian_only"
        elif latin:
            category = "latin_only"
        else:
            category = "no_letters"
        categories[category] += 1
        by_label[label][category] += 1
    return {
        "all": dict(categories),
        "by_label": {label: dict(counts) for label, counts in by_label.items()},
    }


def analyze_records(rows):
    texts = [row["text"] for row in rows]
    labels = [row["label"] for row in rows]
    normalized_keys = [normalize_text(text) for text in texts]
    content_keys = [content_key(text) for text in texts]

    raw_counter = Counter(texts)
    norm_counter = Counter(normalized_keys)
    raw_dup_groups = {key: count for key, count in raw_counter.items() if count > 1}
    norm_dup_groups = {key: count for key, count in norm_counter.items() if count > 1}

    labels_by_norm_key = defaultdict(set)
    rows_by_norm_key = defaultdict(list)
    for row, key in zip(rows, normalized_keys):
        labels_by_norm_key[key].add(row["label"])
        rows_by_norm_key[key].append(row)

    conflict_keys = [
        key for key, label_set in labels_by_norm_key.items() if len(label_set) > 1
    ]
    conflicts = []
    for key in sorted(conflict_keys, key=lambda k: (-len(rows_by_norm_key[k]), k))[:10]:
        label_counts = Counter(row["label"] for row in rows_by_norm_key[key])
        conflicts.append(
            {
                "normalized_text": brief(key, 140),
                "row_ids": [row["id"] for row in rows_by_norm_key[key]],
                "labels": dict(label_counts),
            }
        )

    contentless_rows = [
        row
        for row, key in zip(rows, content_keys)
        if not key
    ]

    return {
        "total_rows": len(rows),
        "label_counts": dict(Counter(labels)),
        "invalid_label_rows": sum(
            label not in ("ham", "spam") for label in labels
        ),
        "empty_text_rows": sum(text.strip() == "" for text in texts),
        "contentless_rows": len(contentless_rows),
        "contentless_examples": [
            {"id": row["id"], "label": row["label"], "text": brief(row["text"], 80)}
            for row in contentless_rows[:10]
        ],
        "exact_raw_duplicates": {
            "groups": len(raw_dup_groups),
            "extra_rows": sum(count - 1 for count in raw_dup_groups.values()),
            "rows_in_groups": sum(
                count for count in raw_dup_groups.values() if count > 1
            ),
        },
        "exact_normalized_duplicates": {
            "groups": len(norm_dup_groups),
            "extra_rows": sum(count - 1 for count in norm_dup_groups.values()),
            "rows_in_groups": sum(
                count for count in norm_dup_groups.values() if count > 1
            ),
            "conflicting_label_groups": len(conflict_keys),
            "conflicting_label_rows": sum(
                len(rows_by_norm_key[key]) for key in conflict_keys
            ),
            "conflict_examples": conflicts,
        },
        "character_and_format_stats": char_stats(texts),
        "mask_token_stats": mask_stats(texts),
        "script_composition_after_mask_removal": script_composition(texts, labels),
    }


# ---------------------------------------------------------------------------
# Near-duplicate detection (character 3-gram Jaccard, approximate blocking)
# ---------------------------------------------------------------------------


def char_shingles(text, size):
    if not text:
        return set()
    if len(text) < size:
        return {text}
    return {text[index : index + size] for index in range(len(text) - size + 1)}


def compute_near_duplicates(dataset_rows):
    """Find near-duplicate pairs on distinct normalized keys.

    Candidate pairs share at least one character 3-gram with document frequency
    between 2 and NEAR_MAX_DF (the rarest NEAR_RARE_K grams per key are used).
    Pairs are reported when Jaccard similarity >= NEAR_DUP_THRESHOLD.
    """
    key_sources = defaultdict(set)
    key_labels_by_source = defaultdict(lambda: defaultdict(set))
    for source, rows in dataset_rows.items():
        for row in rows:
            key = normalize_text(row["text"])
            if not key:
                continue
            key_sources[key].add(source)
            key_labels_by_source[key][source].add(row["label"])

    keys = sorted(key_sources)
    shingle_sets = [
        char_shingles(key, NEAR_SHINGLE_SIZE) for key in keys
    ]
    document_frequency = Counter()
    for shingles in shingle_sets:
        document_frequency.update(shingles)

    postings = defaultdict(list)
    for index, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            if 2 <= document_frequency[shingle] <= NEAR_MAX_DF:
                postings[shingle].append(index)

    within = {
        source: {
            "near_duplicate_pairs": 0,
            "near_duplicate_conflict_pairs": 0,
            "conflict_examples": [],
        }
        for source in dataset_rows
    }
    cross = {
        "method": {
            "shingle_size": NEAR_SHINGLE_SIZE,
            "jaccard_threshold": NEAR_DUP_THRESHOLD,
            "max_document_frequency": NEAR_MAX_DF,
            "rare_shingles_per_text": NEAR_RARE_K,
        },
        "by_dataset_pair": defaultdict(
            lambda: {
                "near_duplicate_pairs": 0,
                "near_duplicate_conflict_pairs": 0,
                "conflict_examples": [],
            }
        ),
        "total_pairs": 0,
        "total_conflict_pairs": 0,
    }

    for index, shingles in enumerate(shingle_sets):
        rare_shingles = [
            shingle
            for shingle in shingles
            if 2 <= document_frequency[shingle] <= NEAR_MAX_DF
        ]
        rare_shingles.sort(key=lambda shingle: document_frequency[shingle])
        candidate_indices = set()
        for shingle in rare_shingles[:NEAR_RARE_K]:
            for other_index in postings[shingle]:
                if other_index > index:
                    candidate_indices.add(other_index)

        key_one = keys[index]
        sources_one = key_sources[key_one]
        for other_index in candidate_indices:
            other_shingles = shingle_sets[other_index]
            intersection = len(shingles & other_shingles)
            union = len(shingles) + len(other_shingles) - intersection
            if not union:
                continue
            similarity = intersection / union
            if similarity < NEAR_DUP_THRESHOLD:
                continue

            key_two = keys[other_index]
            sources_two = key_sources[key_two]

            # Within-dataset near duplicates.
            for source in sorted(sources_one & sources_two):
                labels = (
                    key_labels_by_source[key_one][source]
                    | key_labels_by_source[key_two][source]
                )
                record = within[source]
                record["near_duplicate_pairs"] += 1
                if len(labels) > 1:
                    record["near_duplicate_conflict_pairs"] += 1
                    if len(record["conflict_examples"]) < 5:
                        record["conflict_examples"].append(
                            {
                                "similarity": round(similarity, 3),
                                "text_a": brief(key_one, 100),
                                "text_b": brief(key_two, 100),
                                "labels": sorted(labels),
                            }
                        )

            # Cross-dataset near duplicates.
            dataset_pairs = set()
            for source_one in sources_one:
                for source_two in sources_two:
                    if source_one != source_two:
                        dataset_pairs.add(tuple(sorted((source_one, source_two))))
            for source_a, source_b in dataset_pairs:
                labels_a = key_labels_by_source[key_one].get(source_a, set())
                labels_b = key_labels_by_source[key_two].get(source_b, set())
                labels_reverse_a = key_labels_by_source[key_one].get(source_b, set())
                labels_reverse_b = key_labels_by_source[key_two].get(source_a, set())
                labels = (
                    (labels_a | labels_b)
                    | (labels_reverse_a | labels_reverse_b)
                )
                record = cross["by_dataset_pair"][f"{source_a} vs {source_b}"]
                record["near_duplicate_pairs"] += 1
                cross["total_pairs"] += 1
                if len(labels) > 1:
                    record["near_duplicate_conflict_pairs"] += 1
                    cross["total_conflict_pairs"] += 1
                    if len(record["conflict_examples"]) < 3:
                        record["conflict_examples"].append(
                            {
                                "similarity": round(similarity, 3),
                                "text_a": brief(key_one, 100),
                                "text_b": brief(key_two, 100),
                                "labels": sorted(labels),
                            }
                        )

    return {"within": within, "cross": cross}


# ---------------------------------------------------------------------------
# Cross-dataset overlaps
# ---------------------------------------------------------------------------


def overlap_stats(rows_a, rows_b, key_function):
    """Exact overlap on comparison keys with label agreement."""
    keys_a = defaultdict(list)
    keys_b = defaultdict(list)
    for row in rows_a:
        key = key_function(row["text"])
        if key:
            keys_a[key].append(row["label"])
    for row in rows_b:
        key = key_function(row["text"])
        if key:
            keys_b[key].append(row["label"])

    shared_keys = sorted(set(keys_a) & set(keys_b))
    same_label = 0
    conflicting = 0
    conflict_examples = []
    for key in shared_keys:
        labels_a = set(keys_a[key])
        labels_b = set(keys_b[key])
        if len(labels_a) == 1 and labels_a == labels_b:
            same_label += 1
        else:
            conflicting += 1
            if len(conflict_examples) < 5:
                conflict_examples.append(
                    {
                        "text": brief(key, 120),
                        "labels_a": sorted(labels_a),
                        "labels_b": sorted(labels_b),
                    }
                )
    return {
        "shared_keys": len(shared_keys),
        "rows_in_first": sum(len(keys_a[key]) for key in shared_keys),
        "rows_in_second": sum(len(keys_b[key]) for key in shared_keys),
        "keys_with_same_single_label": same_label,
        "keys_with_conflicting_or_mixed_labels": conflicting,
        "conflict_examples": conflict_examples,
    }


def compute_overlaps(datasets):
    exact = {}
    for name_a, name_b in combinations(
        ["zenodo", "mahdiyar", "euwars_fa", "amir"], 2
    ):
        exact[f"{name_a} vs {name_b}"] = overlap_stats(
            datasets[name_a], datasets[name_b], normalize_text
        )

    core = {}
    for name_a, name_b in [
        ("zenodo", "mahdiyar"),
        ("zenodo", "euwars_fa"),
        ("mahdiyar", "euwars_fa"),
    ]:
        core[f"{name_a}_core vs {name_b}_core"] = overlap_stats(
            datasets[name_a], datasets[name_b], content_key
        )
    return {"exact_normalized": exact, "after_removing_placeholders": core}


def euwars_source_checks(euwars_rows, uci_rows):
    """Check the English portion of euwars against the project's UCI dataset."""
    persian_re = re.compile(r"[\u0600-\u06FF]")

    def english_key(text):
        return " ".join(re.findall(r"[a-z]+", unicodedata.normalize("NFKC", text).lower()))

    uci_labels_by_key = defaultdict(set)
    for label, text in uci_rows:
        key = english_key(text)
        if key:
            uci_labels_by_key[key].add(label)

    first_persian_line = next(
        (
            row["line_number"]
            for row in euwars_rows
            if persian_re.search(row["text"])
        ),
        None,
    )
    english_rows = [
        row
        for row in euwars_rows
        if first_persian_line is None or row["line_number"] < first_persian_line
    ]
    matched = 0
    label_consistent = 0
    unmatched_examples = []
    for row in english_rows:
        key = english_key(row["text"])
        if key in uci_labels_by_key:
            matched += 1
            if row["label"] in uci_labels_by_key[key]:
                label_consistent += 1
        elif len(unmatched_examples) < 5:
            unmatched_examples.append(
                {
                    "line_number": row["line_number"],
                    "label": row["label"],
                    "text": brief(row["text"], 120),
                }
            )
    section_rows = [
        row
        for row in euwars_rows
        if first_persian_line is not None and row["line_number"] >= first_persian_line
    ]
    return {
        "first_line_containing_persian_script": first_persian_line,
        "english_prefix_rows": len(english_rows),
        "english_prefix_labels": dict(Counter(row["label"] for row in english_rows)),
        "english_prefix_matching_uci_letters_only": matched,
        "english_prefix_label_consistent_with_uci": label_consistent,
        "english_prefix_unmatched_examples": unmatched_examples,
        "persian_section_rows": len(section_rows),
        "persian_section_label_counts": dict(
            Counter(row["label"] for row in section_rows)
        ),
        "persian_section_rows_without_persian_script": sum(
            not persian_re.search(row["text"]) for row in section_rows
        ),
    }


def compare_classifier_repo_with_uci(repo_summary, folder, uci_rows):
    path = RAW_DIR / folder
    uci_texts = {text.strip() for _, text in uci_rows}
    train_texts = []
    with open(path / "train.csv", "r", encoding="cp1252", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        for row in reader:
            if len(row) > 1:
                train_texts.append(row[1].strip())
    test_texts = []
    with open(path / "test.csv", "r", encoding="cp1252", newline="") as file:
        reader = csv.reader(file)
        next(reader, None)
        for row in reader:
            if row:
                test_texts.append(row[0].strip())
    repo_summary["train_rows_exact_match_in_project_uci"] = sum(
        text in uci_texts for text in train_texts
    )
    repo_summary["test_rows_exact_match_in_project_uci"] = sum(
        text in uci_texts for text in test_texts
    )
    return repo_summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    zenodo_rows = load_zenodo()
    mahdiyar_rows = load_mahdiyar()
    euwars_rows, euwars_malformed = load_euwars()
    amir_rows = load_amir()
    uci_rows = load_uci()

    euwars_check = euwars_source_checks(euwars_rows, uci_rows)
    first_persian_line = euwars_check["first_line_containing_persian_script"]
    euwars_persian_rows = [
        row
        for row in euwars_rows
        if first_persian_line is not None and row["line_number"] >= first_persian_line
    ]
    for row in euwars_persian_rows:
        row["id"] = f"euwars_fa:{row['line_number']}"

    message_datasets = {
        "zenodo": zenodo_rows,
        "mahdiyar": mahdiyar_rows,
        "euwars": euwars_rows,
        "euwars_fa": euwars_persian_rows,
        "amir": amir_rows,
    }

    analyses = {
        name: analyze_records(rows)
        for name, rows in message_datasets.items()
    }
    near_duplicates = compute_near_duplicates(
        {
            "zenodo": zenodo_rows,
            "mahdiyar": mahdiyar_rows,
            "euwars_fa": euwars_persian_rows,
            "amir": amir_rows,
        }
    )
    for name in ["zenodo", "mahdiyar", "euwars_fa", "amir"]:
        analyses[name]["near_duplicates"] = near_duplicates["within"][name]

    overlaps = compute_overlaps(
        {
            "zenodo": zenodo_rows,
            "mahdiyar": mahdiyar_rows,
            "euwars_fa": euwars_persian_rows,
            "amir": amir_rows,
        }
    )

    semnan = load_semnan()
    classifiers = {
        "masoudjawnf/Spam-Message-Classifier": compare_classifier_repo_with_uci(
            load_classifier_repo("masoudjawnf_spam_message_classifier"),
            "masoudjawnf_spam_message_classifier",
            uci_rows,
        ),
        "sanaz-all/spam-message-classifier": compare_classifier_repo_with_uci(
            load_classifier_repo("sanaz_all_spam_message_classifier"),
            "sanaz_all_spam_message_classifier",
            uci_rows,
        ),
    }

    results = {
        "audit_date": "2026-12-28",
        "normalization_steps_used_for_comparison_only": NORMALIZATION_STEPS,
        "near_duplicate_method": near_duplicates["cross"]["method"],
        "datasets": analyses,
        "source_checks": {
            "euwars_vs_project_uci": euwars_check,
            "euwars_malformed_lines": euwars_malformed,
        },
        "overlaps": overlaps,
        "near_duplicate_overlaps_between_sources": near_duplicates["cross"],
        "semnan_lexicon": semnan,
        "spam_message_classifier_repos": classifiers,
        "raw_file_hashes": {
            "zenodo_sqlite": sha256_file(
                RAW_DIR / "zenodo_7832188" / "PSSCv0.3.sqlite3"
            ),
            "zenodo_readme": sha256_file(
                RAW_DIR / "zenodo_7832188" / "README.md"
            ),
            "mahdiyar_json": sha256_file(
                RAW_DIR / "mahdiyarghd_sms_spam_dataset" / "data.json"
            ),
            "euwars_archive": sha256_file(
                RAW_DIR / "euwars_sms" / "Archive.txt"
            ),
            "amir_spam": sha256_file(
                RAW_DIR
                / "amirlavasani_spamdetection"
                / "data"
                / "spam_norm.txt"
            ),
            "amir_not_spam": sha256_file(
                RAW_DIR
                / "amirlavasani_spamdetection"
                / "data"
                / "not_spam_norm.txt"
            ),
            "semnan_txt": sha256_file(
                RAW_DIR / "semnan_persian_sms_spam_word" / "spam-words.txt"
            ),
            "semnan_json": sha256_file(
                RAW_DIR / "semnan_persian_sms_spam_word" / "spam-words.json"
            ),
        },
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("Audit summary written to:", SUMMARY_PATH)
    for name in ["zenodo", "mahdiyar", "euwars_fa", "amir"]:
        item = analyses[name]
        print(f"\n{name}: rows={item['total_rows']} labels={item['label_counts']}")
        print(
            "  exact raw dup extra rows:",
            item["exact_raw_duplicates"]["extra_rows"],
            "| normalized dup extra rows:",
            item["exact_normalized_duplicates"]["extra_rows"],
            "| conflict rows:",
            item["exact_normalized_duplicates"]["conflicting_label_rows"],
        )
        print(
            "  near pairs:",
            item["near_duplicates"]["near_duplicate_pairs"],
            "| near conflict pairs:",
            item["near_duplicates"]["near_duplicate_conflict_pairs"],
        )
        print(
            "  empty:",
            item["empty_text_rows"],
            "| contentless:",
            item["contentless_rows"],
        )
    print("\nOverlap (after removing placeholders):")
    for name, item in overlaps["after_removing_placeholders"].items():
        print(
            f"  {name}: keys={item['shared_keys']} "
            f"rows=({item['rows_in_first']},{item['rows_in_second']}) "
            f"label_conflicts={item['keys_with_conflicting_or_mixed_labels']}"
        )
    print("\nCross-source near pairs:")
    for name, item in near_duplicates["cross"]["by_dataset_pair"].items():
        print(
            f"  {name}: pairs={item['near_duplicate_pairs']} "
            f"conflicts={item['near_duplicate_conflict_pairs']}"
        )


if __name__ == "__main__":
    main()
