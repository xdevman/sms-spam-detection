import csv
import json
import random
import tempfile
import unittest
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

import persian_spam
from dataset_audit import audit, prepare_persian


def make_row(source_number, text, label):
    return {
        "source_id": f"zenodo:{source_number}",
        "label": label,
        "raw_text": text,
        "comparison_key": prepare_persian.normalize_comparison(text),
        "content_key": prepare_persian.content_key(text),
        "model_text": prepare_persian.normalize_for_model(text),
        "status": "modelling",
        "reason": "",
        "related_ids": "",
        "group_id": "",
        "split": "",
    }


def write_prepared_csv(path, rows):
    fieldnames = ["source_id", "label", "raw_text", "model_text", "group_id", "split"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class NormalizationTests(unittest.TestCase):
    def test_persian_and_arabic_variants(self):
        raw = "كِتابي ۱۲٣ ٤٥٦"
        self.assertEqual(prepare_persian.normalize_for_model(raw), "کتابی 123 456")

    def test_zwnj_and_punctuation(self):
        raw = "می\u200cروم، Hello! 100%"
        self.assertEqual(
            prepare_persian.normalize_for_model(raw), "می روم hello 100"
        )

    def test_nfkc_normalization(self):
        self.assertEqual(
            prepare_persian.normalize_for_model("ＡＢＣ１２３"), "abc123"
        )

    def test_masks_become_tokens_for_model(self):
        raw = "شماره &phone و لینک &link"
        self.assertEqual(
            prepare_persian.normalize_for_model(raw),
            "شماره phonemask و لینک linkmask",
        )

    def test_content_key_ignores_masks(self):
        self.assertEqual(prepare_persian.content_key("&name &phone"), "")
        self.assertNotEqual(prepare_persian.content_key("سلام &name"), "")

    def test_comparison_key_matches_audit_normalization(self):
        samples = [
            "كِتابي ۱۲٣",
            "می\u200cروم، hello!",
            "متن &number با &link",
            "ＡＢＣ１２３",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(
                    prepare_persian.normalize_comparison(text),
                    audit.normalize_text(text),
                )


class PreparationTests(unittest.TestCase):
    def build_synthetic_rows(self):
        alphabet = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
        rows = []
        for index in range(40):
            generator = random.Random(1000 + index)
            unique_words = "".join(
                generator.choice(alphabet) for _ in range(60)
            )
            text = f"آزمایش {unique_words} پایان {index}"
            label = "spam" if index % 2 else "ham"
            rows.append(make_row(len(rows) + 1, text, label))

        rows.append(make_row(41, "&name &phone", "ham"))

        conflict_text = "متن مشترک برای آزمایش تعارض"
        rows.append(make_row(42, conflict_text, "ham"))
        rows.append(make_row(43, conflict_text, "spam"))

        duplicate_text = "پیام تکراری برای آزمایش حذف"
        rows.append(make_row(44, duplicate_text, "ham"))
        rows.append(make_row(45, duplicate_text, "ham"))
        rows.append(make_row(46, duplicate_text, "ham"))

        near_conflict_base = (
            "این پیام طولانی اول برای بررسی تعارض نزدیک "
            "در آزمایش نوشته شده است "
        ) * 4
        rows.append(make_row(47, near_conflict_base + "الف", "ham"))
        rows.append(make_row(48, near_conflict_base + "ب", "spam"))

        near_same_base = (
            "متن دوم و بلند دیگر برای بررسی خوشه بندی نزدیک "
            "در آزمایش است "
        ) * 4
        rows.append(make_row(49, near_same_base + "پ", "spam"))
        rows.append(make_row(50, near_same_base + "ت", "spam"))
        return rows

    def test_prepare_rows_logs_decisions_and_prevents_leakage(self):
        rows = self.build_synthetic_rows()
        result = prepare_persian.prepare_rows(rows)

        self.assertEqual(len(result), 50)
        by_number = {
            int(row["source_id"].split(":", 1)[1]): row for row in result
        }
        self.assertEqual(
            by_number[41]["status"], "quarantined_contentless"
        )
        self.assertEqual(by_number[42]["status"], "quarantined_label_conflict")
        self.assertEqual(by_number[43]["status"], "quarantined_label_conflict")
        self.assertEqual(by_number[44]["status"], "modelling")
        self.assertEqual(by_number[45]["status"], "excluded_duplicate")
        self.assertEqual(by_number[46]["status"], "excluded_duplicate")
        self.assertEqual(
            by_number[47]["status"], "quarantined_near_conflict"
        )
        self.assertEqual(
            by_number[48]["status"], "quarantined_near_conflict"
        )
        self.assertEqual(by_number[49]["status"], "modelling")
        self.assertEqual(by_number[50]["status"], "modelling")

        self.assertEqual(by_number[49]["group_id"], by_number[50]["group_id"])
        self.assertEqual(by_number[49]["split"], by_number[50]["split"])

        modelling = [row for row in result if row["status"] == "modelling"]
        self.assertEqual(len(modelling), 43)
        for row in modelling:
            self.assertTrue(row["group_id"])
            self.assertIn(row["split"], {"train", "test"})
        for row in result:
            if row["status"] != "modelling":
                self.assertTrue(row["reason"])

        train = [row for row in modelling if row["split"] == "train"]
        test = [row for row in modelling if row["split"] == "test"]
        self.assertTrue(train)
        self.assertTrue(test)
        self.assertFalse(
            {row["comparison_key"] for row in train}
            & {row["comparison_key"] for row in test}
        )
        self.assertFalse(
            {row["group_id"] for row in train}
            & {row["group_id"] for row in test}
        )


class PreparedDataValidationTests(unittest.TestCase):
    def build_valid_rows(self):
        return [
            {
                "source_id": "zenodo:1",
                "label": "ham",
                "raw_text": "سلام",
                "model_text": "سلام",
                "group_id": "g1",
                "split": "train",
            },
            {
                "source_id": "zenodo:2",
                "label": "spam",
                "raw_text": "جایزه",
                "model_text": "جایزه",
                "group_id": "g2",
                "split": "test",
            },
        ]

    def test_missing_file(self):
        with self.assertRaisesRegex(FileNotFoundError, "prepare_persian.py"):
            persian_spam.load_prepared_data(Path("does-not-exist.csv"))

    def test_valid_data_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared.csv"
            write_prepared_csv(path, self.build_valid_rows())
            loaded = persian_spam.load_prepared_data(path)
        self.assertEqual(len(loaded), 2)

    def test_invalid_records_are_rejected(self):
        cases = {
            "missing column": "missing columns",
            "bad label": "labels other than ham/spam",
            "empty model text": "empty model_text",
            "duplicate source id": "duplicate source_id",
            "group in both splits": "Groups appear in both train and test",
            "same text in both splits": "Identical model_text",
        }
        for mutation, message in cases.items():
            with self.subTest(name=mutation):
                rows = [dict(row) for row in self.build_valid_rows()]
                if mutation == "bad label":
                    rows[0]["label"] = "unknown"
                elif mutation == "empty model text":
                    rows[0]["model_text"] = " "
                elif mutation == "duplicate source id":
                    rows[1]["source_id"] = rows[0]["source_id"]
                elif mutation == "group in both splits":
                    rows[1]["group_id"] = rows[0]["group_id"]
                elif mutation == "same text in both splits":
                    rows[1]["model_text"] = rows[0]["model_text"]
                elif mutation == "missing column":
                    for row in rows:
                        row.pop("raw_text")
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "prepared.csv"
                    fieldnames = (
                        ["source_id", "label", "model_text", "group_id", "split"]
                        if mutation == "missing column"
                        else [
                            "source_id",
                            "label",
                            "raw_text",
                            "model_text",
                            "group_id",
                            "split",
                        ]
                    )
                    with path.open("w", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
                    with self.assertRaisesRegex(ValueError, message):
                        persian_spam.load_prepared_data(path)


class EvaluationTests(unittest.TestCase):
    def test_evaluate_predictions_metrics(self):
        metrics = persian_spam.evaluate_predictions(
            ["ham", "ham", "spam", "spam"], ["ham", "spam", "ham", "spam"]
        )
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision_spam"], 0.5)
        self.assertEqual(metrics["recall_spam"], 0.5)
        self.assertEqual(metrics["f1_spam"], 0.5)
        self.assertEqual(
            metrics["confusion_matrix"]["matrix"], [[1, 1], [1, 1]]
        )

    def test_fit_and_evaluate_fits_on_training_text_only(self):
        result = persian_spam.fit_and_evaluate(
            "test_nb",
            "test model",
            CountVectorizer(),
            MultinomialNB(),
            [
                "خرید رایگان جایزه",
                "برنده جایزه ویژه",
                "سلام مامان شب",
                "سلام دوست روز",
            ],
            ["spam", "spam", "ham", "ham"],
            ["جایزه رایگان", "سلام خانه"],
            ["spam", "ham"],
        )
        self.assertEqual(result.predictions, ["spam", "ham"])
        self.assertNotIn("خانه", result.vectorizer.vocabulary_)
        self.assertEqual(result.metrics["accuracy"], 1.0)
        self.assertEqual(result.metrics["n_features"], 10)


class LocalPreparedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not persian_spam.DATA_PATH.exists():
            raise unittest.SkipTest("local prepared Persian data is not available")
        cls.data = persian_spam.load_prepared_data(persian_spam.DATA_PATH)

    def test_expected_counts_and_split_integrity(self):
        data = self.data
        self.assertEqual(len(data), 4173)
        self.assertEqual(
            data["label"].value_counts().to_dict(),
            {"ham": 2143, "spam": 2030},
        )
        train = data[data["split"] == "train"]
        test = data[data["split"] == "test"]
        self.assertEqual(len(train), 3338)
        self.assertEqual(len(test), 835)
        self.assertEqual(
            train["label"].value_counts().to_dict(),
            {"ham": 1714, "spam": 1624},
        )
        self.assertEqual(
            test["label"].value_counts().to_dict(),
            {"ham": 429, "spam": 406},
        )
        self.assertEqual(data["group_id"].nunique(), 3949)
        self.assertFalse(
            set(train["group_id"]) & set(test["group_id"])
        )
        self.assertFalse(
            set(train["model_text"]) & set(test["model_text"])
        )

    def test_model_text_matches_normalization(self):
        expected = self.data["raw_text"].map(
            prepare_persian.normalize_for_model
        )
        self.assertTrue((self.data["model_text"] == expected).all())

    def test_manifest_and_summary_match_prepared_data(self):
        manifest_path = persian_spam.DATA_PATH.with_name("row_manifest.csv")
        if not manifest_path.exists():
            self.skipTest("local row manifest is not available")
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            manifest = list(csv.DictReader(handle))
        self.assertEqual(len(manifest), 4324)
        modelling = {
            row["source_id"]: (row["group_id"], row["split"])
            for row in manifest
            if row["status"] == "modelling"
        }
        prepared = {
            row["source_id"]: (row["group_id"], row["split"])
            for _, row in self.data.iterrows()
        }
        self.assertEqual(modelling, prepared)
        self.assertEqual(persian_spam.load_raw_row_count(), 4324)

        summary_path = persian_spam.DATA_PATH.with_name(
            "preparation_summary.json"
        )
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["raw_rows"], 4324)
            self.assertEqual(summary["modelling_rows"], 4173)

    def test_selected_char_model_reproduces_test_metrics(self):
        train = self.data[self.data["split"] == "train"]
        test = self.data[self.data["split"] == "test"]
        result = persian_spam.fit_and_evaluate(
            "LinearSVC_char_tfidf",
            "reproduction check",
            persian_spam.make_char_vectorizer(),
            persian_spam.make_linear_svc(1.0),
            train["model_text"].tolist(),
            train["label"].tolist(),
            test["model_text"].tolist(),
            test["label"].tolist(),
        )
        metrics = result.metrics
        self.assertEqual(
            metrics["confusion_matrix"]["matrix"], [[410, 19], [19, 387]]
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.9545, places=4)
        self.assertAlmostEqual(metrics["f1_spam"], 0.9532, places=4)


if __name__ == "__main__":
    unittest.main()
