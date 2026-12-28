#!/usr/bin/env python3
"""Prepare a transparent modelling view of Zenodo PSSC v0.3.

The raw snapshot under dataset_audit/raw/zenodo_7832188/ is never modified.
Every raw row receives an explicit decision in the manifest:
  - modelling
  - excluded_duplicate
  - quarantined_contentless
  - quarantined_label_conflict
  - quarantined_near_conflict

The held-out test split is grouped by normalized-duplicate keys and
near-duplicate clusters so the same message/template cannot appear in both
train and test.  No row is deleted silently.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
RAW_DB = BASE_DIR / "raw" / "zenodo_7832188" / "PSSCv0.3.sqlite3"
OUT_DIR = PROJECT_DIR / "dataset" / "persian"

RANDOM_STATE = 42
N_SPLITS = 5

# Near-duplicate settings copied from the audit for consistency.
NEAR_DUP_THRESHOLD = 0.80
NEAR_SHINGLE_SIZE = 3
NEAR_MAX_DF = 150
NEAR_RARE_K = 25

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
DROP_CODEPOINTS = set(range(0x064B, 0x0660)) | {
    0x0670,
    0x0640,
    0x061C,
    0x200E,
    0x200F,
    0xFEFF,
}

# Zenodo masks are given explicit, collision-resistant tokens for modelling.
MASK_TO_TOKEN = {
    "number": "numbermask",
    "link": "linkmask",
    "english": "englishmask",
    "emoji": "emojimask",
    "phone": "phonemask",
    "name": "namemask",
    "date": "datemask",
    "time": "timemask",
}
MASK_RE = re.compile(r"&(number|link|english|emoji|phone|name|date|time)[A-Za-z_]*")


def _alnum_only(text: str) -> str:
    characters = []
    for character in text:
        codepoint = ord(character)
        if codepoint in DROP_CODEPOINTS:
            continue
        if character in "\u200c\u200d":
            characters.append(" ")
            continue
        # Keep all letters and digits; everything else becomes a separator.
        characters.append(character if character.isalnum() else " ")
    return " ".join("".join(characters).lower().split())


def normalize_comparison(text: str) -> str:
    """Comparison key used by the audit (identical to audit.normalize_text)."""
    value = unicodedata.normalize("NFKC", str(text)).translate(CHAR_MAP)
    return _alnum_only(value)


def content_key(text: str) -> str:
    """Key after removing placeholders; empty means no real content."""
    return normalize_comparison(MASK_RE.sub(" ", str(text)))


def normalize_for_model(text: str) -> str:
    """Normalize a message for feature extraction while keeping digits.

    Zenodo placeholders are mapped to descriptive tokens (``numbermask``,
    ``linkmask``, ...).  Persian/Arabic variants are unified, digits are
    converted to ASCII and preserved, and punctuation becomes whitespace.
    """
    value = MASK_RE.sub(lambda match: f" {MASK_TO_TOKEN[match.group(1)]} ", str(text))
    value = unicodedata.normalize("NFKC", value).translate(CHAR_MAP)
    return _alnum_only(value)


def char_shingles(text: str, size: int = NEAR_SHINGLE_SIZE) -> set[str]:
    if not text:
        return set()
    if len(text) < size:
        return {text}
    return {text[index : index + size] for index in range(len(text) - size + 1)}


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def near_duplicate_edges(keys: list[str]) -> list[tuple[int, int, float]]:
    """Return near-duplicate edges using the audited blocking method."""
    shingle_sets = [char_shingles(key) for key in keys]
    document_frequency = Counter()
    for shingles in shingle_sets:
        document_frequency.update(shingles)

    postings = defaultdict(list)
    for index, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            if 2 <= document_frequency[shingle] <= NEAR_MAX_DF:
                postings[shingle].append(index)

    edges: list[tuple[int, int, float]] = []
    for index, shingles in enumerate(shingle_sets):
        rare_shingles = [
            shingle
            for shingle in shingles
            if 2 <= document_frequency[shingle] <= NEAR_MAX_DF
        ]
        rare_shingles.sort(key=lambda shingle: document_frequency[shingle])
        candidates = set()
        for shingle in rare_shingles[:NEAR_RARE_K]:
            for other_index in postings[shingle]:
                if other_index > index:
                    candidates.add(other_index)

        for other_index in candidates:
            other_shingles = shingle_sets[other_index]
            intersection = len(shingles & other_shingles)
            union_size = len(shingles) + len(other_shingles) - intersection
            if not union_size:
                continue
            similarity = intersection / union_size
            if similarity >= NEAR_DUP_THRESHOLD:
                edges.append((index, other_index, similarity))
    return edges


def source_number(source_id: str) -> int:
    return int(source_id.split(":", 1)[1])


def load_raw_rows() -> list[dict]:
    if not RAW_DB.exists():
        raise FileNotFoundError(f"Raw Zenodo snapshot not found: {RAW_DB}")

    uri = f"file:{RAW_DB.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        records = connection.execute(
            "SELECT id, label, text FROM SMS ORDER BY id"
        ).fetchall()
    finally:
        connection.close()

    rows = []
    for row_id, raw_label, raw_text in records:
        label = str(raw_label).strip().lower()
        if label not in {"ham", "spam"}:
            raise ValueError(f"Unexpected label for zenodo:{row_id}: {raw_label!r}")
        text = "" if raw_text is None else str(raw_text)
        rows.append(
            {
                "source_id": f"zenodo:{row_id}",
                "label": label,
                "raw_text": text,
                "comparison_key": normalize_comparison(text),
                "content_key": content_key(text),
                "model_text": normalize_for_model(text),
                "status": "modelling",
                "reason": "",
                "related_ids": "",
                "group_id": "",
                "split": "",
            }
        )
    return rows


def prepare_rows(rows: list[dict]) -> list[dict]:
    # 1. Contentless records: no letters/digits remain after removing masks.
    for row in rows:
        if not row["content_key"]:
            row["status"] = "quarantined_contentless"
            row["reason"] = "no letters or digits remain after removing mask placeholders"

    # 2. Normalized duplicate groups with conflicting labels -> quarantine all.
    by_key = defaultdict(list)
    for row in rows:
        if row["status"] == "modelling":
            by_key[row["comparison_key"]].append(row)
    for group in by_key.values():
        labels = {row["label"] for row in group}
        if len(labels) > 1:
            ids = ", ".join(row["source_id"] for row in group)
            for row in group:
                row["status"] = "quarantined_label_conflict"
                row["reason"] = "same normalized key has both ham and spam labels"
                row["related_ids"] = ids

    # 3. Exact normalized duplicates within the remaining clean records.
    seen_by_key = {}
    for row in rows:
        if row["status"] != "modelling":
            continue
        key = row["comparison_key"]
        if key in seen_by_key:
            kept = seen_by_key[key]
            row["status"] = "excluded_duplicate"
            row["reason"] = "normalized duplicate of an earlier row"
            row["related_ids"] = kept["source_id"]
        else:
            seen_by_key[key] = row

    # 4. Cluster near duplicates among the remaining modelling rows.
    modelling_rows = [row for row in rows if row["status"] == "modelling"]
    keys = [row["comparison_key"] for row in modelling_rows]
    edges = near_duplicate_edges(keys)
    union_find = UnionFind(len(modelling_rows))
    for left, right, _similarity in edges:
        union_find.union(left, right)

    clusters = defaultdict(list)
    for index, row in enumerate(modelling_rows):
        clusters[union_find.find(index)].append(index)

    for _root, indices in sorted(
        clusters.items(),
        key=lambda item: min(
            source_number(modelling_rows[i]["source_id"]) for i in item[1]
        ),
    ):
        labels = {modelling_rows[index]["label"] for index in indices}
        if len(indices) > 1 and len(labels) > 1:
            ids = ", ".join(modelling_rows[index]["source_id"] for index in indices)
            for index in indices:
                row = modelling_rows[index]
                row["status"] = "quarantined_near_conflict"
                row["reason"] = (
                    "near-duplicate cluster contains both ham and spam labels "
                    "(character 3-gram Jaccard >= 0.80)"
                )
                row["related_ids"] = ids

    # 5. Assign deterministic cluster IDs to remaining modelling rows.
    remaining_clusters = defaultdict(list)
    for index, row in enumerate(modelling_rows):
        if row["status"] == "modelling":
            remaining_clusters[union_find.find(index)].append(index)

    ordered_clusters = sorted(
        remaining_clusters.items(),
        key=lambda item: min(
            source_number(modelling_rows[i]["source_id"]) for i in item[1]
        ),
    )
    for cluster_number, (_root, indices) in enumerate(ordered_clusters, start=1):
        group_id = f"g{cluster_number:04d}"
        for index in indices:
            modelling_rows[index]["group_id"] = group_id

    # 6. Grouped, label-stratified 80/20 split; fold 0 is the fixed test fold.
    final_rows = [row for row in rows if row["status"] == "modelling"]
    texts = [row["model_text"] for row in final_rows]
    labels = [row["label"] for row in final_rows]
    groups = [row["group_id"] for row in final_rows]

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    fold_assignments = list(splitter.split(texts, labels, groups))
    _train_index, test_index = fold_assignments[0]
    test_set = set(test_index)
    for index, row in enumerate(final_rows):
        row["split"] = "test" if index in test_set else "train"

    # 7. Leakage checks.
    train_rows = [row for row in final_rows if row["split"] == "train"]
    test_rows = [row for row in final_rows if row["split"] == "test"]
    if not train_rows or not test_rows:
        raise RuntimeError("Grouped split produced an empty train or test set")

    shared_keys = {row["comparison_key"] for row in train_rows} & {
        row["comparison_key"] for row in test_rows
    }
    if shared_keys:
        raise RuntimeError(
            f"Normalized keys overlap between train and test: {len(shared_keys)}"
        )
    shared_groups = {row["group_id"] for row in train_rows} & {
        row["group_id"] for row in test_rows
    }
    if shared_groups:
        raise RuntimeError(
            f"Groups overlap between train and test: {len(shared_groups)}"
        )

    group_labels = defaultdict(set)
    for row in final_rows:
        group_labels[row["group_id"]].add(row["label"])
    mixed_groups = [
        group_id for group_id, labels in group_labels.items() if len(labels) > 1
    ]
    if mixed_groups:
        raise RuntimeError(
            f"Modelling groups contain mixed labels: {mixed_groups[:5]}"
        )

    # Near-duplicate edges must also never cross the train/test boundary.
    index_by_id = {
        row["source_id"]: index for index, row in enumerate(final_rows)
    }
    split_by_index = {
        index: row["split"] for index, row in enumerate(final_rows)
    }
    for left, right, _similarity in edges:
        left_row = modelling_rows[left]
        right_row = modelling_rows[right]
        if left_row["status"] != "modelling" or right_row["status"] != "modelling":
            continue
        left_index = index_by_id[left_row["source_id"]]
        right_index = index_by_id[right_row["source_id"]]
        if split_by_index[left_index] != split_by_index[right_index]:
            raise RuntimeError(
                "Near-duplicate rows were split across train and test"
            )

    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = prepare_rows(load_raw_rows())
    rows.sort(key=lambda row: source_number(row["source_id"]))

    status_counts = Counter(row["status"] for row in rows)
    status_label_counts = defaultdict(Counter)
    for row in rows:
        status_label_counts[row["status"]][row["label"]] += 1

    final_rows = [row for row in rows if row["status"] == "modelling"]
    train_rows = [row for row in final_rows if row["split"] == "train"]
    test_rows = [row for row in final_rows if row["split"] == "test"]
    group_ids = {row["group_id"] for row in final_rows}
    multi_row_groups = Counter(row["group_id"] for row in final_rows)
    multi_clusters = sum(1 for count in multi_row_groups.values() if count > 1)

    write_csv(
        OUT_DIR / "modelling_rows.csv",
        final_rows,
        ["source_id", "label", "raw_text", "model_text", "group_id", "split"],
    )
    write_csv(
        OUT_DIR / "row_manifest.csv",
        rows,
        [
            "source_id",
            "label",
            "raw_text",
            "status",
            "reason",
            "related_ids",
            "group_id",
            "split",
        ],
    )

    summary = {
        "source": {
            "name": "Zenodo PSSC v0.3",
            "url": "https://zenodo.org/records/7832188",
            "doi": "10.5281/zenodo.7832188",
            "license": None,
            "license_warning": (
                "No explicit license is declared; this prepared view is for local "
                "academic analysis pending author permission. Do not redistribute."
            ),
        },
        "raw_rows": len(rows),
        "status_counts": dict(status_counts),
        "status_label_counts": {
            status: dict(counts) for status, counts in status_label_counts.items()
        },
        "modelling_rows": len(final_rows),
        "modelling_label_counts": dict(Counter(row["label"] for row in final_rows)),
        "split_counts": {
            "train": len(train_rows),
            "test": len(test_rows),
        },
        "split_label_counts": {
            "train": dict(Counter(row["label"] for row in train_rows)),
            "test": dict(Counter(row["label"] for row in test_rows)),
        },
        "group_counts": {
            "total_groups": len(group_ids),
            "multi_row_groups": multi_clusters,
            "max_group_size": max(multi_row_groups.values()) if multi_row_groups else 0,
        },
        "preprocessing": {
            "comparison_key": (
                "NFKC; Arabic/Persian letter unification; Persian/Arabic digits -> "
                "ASCII; diacritics/tatweel/bidi marks removed; ZWNJ/ZWJ -> space; "
                "non-alphanumeric -> space; lowercase; collapse whitespace"
            ),
            "model_tokens": "Zenodo masks mapped to numbermask/linkmask/etc. tokens",
            "mask_mapping": MASK_TO_TOKEN,
            "near_duplicate_method": {
                "shingle_size": NEAR_SHINGLE_SIZE,
                "jaccard_threshold": NEAR_DUP_THRESHOLD,
                "blocking": f"rarest {NEAR_RARE_K} 3-grams with df 2-{NEAR_MAX_DF}",
            },
            "split_method": (
                f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, "
                f"random_state={RANDOM_STATE}); fold 0 held out as test"
            ),
        },
    }
    (OUT_DIR / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    raw_ham = sum(row["label"] == "ham" for row in rows)
    raw_spam = sum(row["label"] == "spam" for row in rows)
    modelling_ham = sum(row["label"] == "ham" for row in final_rows)
    modelling_spam = sum(row["label"] == "spam" for row in final_rows)

    readme = f"""# Prepared Persian SMS data (Zenodo PSSC v0.3)

This directory is derived from `dataset_audit/raw/zenodo_7832188/PSSCv0.3.sqlite3`
by `dataset_audit/prepare_persian.py`. The raw snapshot is not modified.

- Source: https://zenodo.org/records/7832188 (DOI 10.5281/zenodo.7832188)
- Raw rows: {len(rows)} (ham {raw_ham}, spam {raw_spam})
- Modelling rows: {len(final_rows)} (ham {modelling_ham}, spam {modelling_spam})
- Train / test: {len(train_rows)} / {len(test_rows)} (grouped split; fold 0 test)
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
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    print("Prepared Persian dataset from Zenodo PSSC v0.3")
    print(f"Raw rows: {len(rows)}")
    for status in (
        "modelling",
        "excluded_duplicate",
        "quarantined_contentless",
        "quarantined_label_conflict",
        "quarantined_near_conflict",
    ):
        counts = status_label_counts[status]
        print(f"  {status}: {status_counts[status]} ({dict(counts)})")
    print(
        f"Train: {len(train_rows)} ({dict(Counter(r['label'] for r in train_rows))})"
    )
    print(f"Test:  {len(test_rows)} ({dict(Counter(r['label'] for r in test_rows))})")
    max_group_size = max(multi_row_groups.values()) if multi_row_groups else 0
    print(
        f"Groups: {len(group_ids)} ({multi_clusters} multi-row clusters, "
        f"max size {max_group_size})"
    )
    print(f"Wrote: {OUT_DIR / 'modelling_rows.csv'}")
    print(f"Wrote: {OUT_DIR / 'row_manifest.csv'}")
    print(f"Wrote: {OUT_DIR / 'preparation_summary.json'}")


if __name__ == "__main__":
    main()
