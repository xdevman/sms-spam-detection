"""Persian SMS Spam Detection using the audited Zenodo PSSC v0.3 dataset.

Run `python dataset_audit/prepare_persian.py` once before running this script.
The prepared data already contain the fixed grouped train/test split; labels are
`ham` (not spam) and `spam`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from dataset_audit.prepare_persian import normalize_for_model

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "persian" / "modelling_rows.csv"
PREPARATION_SUMMARY_PATH = (
    BASE_DIR / "dataset" / "persian" / "preparation_summary.json"
)
RESULTS_DIR = BASE_DIR / "results"
METRICS_PATH = RESULTS_DIR / "persian_metrics.json"
COMPARISON_PATH = RESULTS_DIR / "persian_model_comparison.csv"
PREDICTIONS_PATH = RESULTS_DIR / "persian_test_predictions.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "persian_confusion_matrix.png"

RANDOM_STATE = 42
N_SPLITS = 5
C_GRID = [0.25, 0.5, 1.0, 2.0]


@dataclass
class ModelResult:
    name: str
    description: str
    model: object
    vectorizer: object
    predictions: list[str]
    decision_scores: list[float] | None
    metrics: dict
    is_selected: bool = False


def load_prepared_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared Persian data not found: {path}\n"
            "Run: python dataset_audit/prepare_persian.py"
        )
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"source_id", "label", "raw_text", "model_text", "group_id", "split"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Prepared data is missing columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Prepared data is empty")
    if not set(data["label"]).issubset({"ham", "spam"}):
        raise ValueError("Prepared data contains labels other than ham/spam")
    if not set(data["split"]).issubset({"train", "test"}):
        raise ValueError("Prepared data contains unexpected split values")
    if not {"train", "test"}.issubset(set(data["split"])):
        raise ValueError("Prepared data must contain both train and test rows")
    for column in ("source_id", "model_text", "group_id"):
        if data[column].str.strip().eq("").any():
            raise ValueError(f"Prepared data contains empty {column} values")
    if data["source_id"].duplicated().any():
        raise ValueError("Prepared data contains duplicate source_id values")

    group_splits = data.groupby("group_id")["split"].nunique()
    leaked_groups = group_splits[group_splits > 1].index.tolist()
    if leaked_groups:
        raise ValueError(
            f"Groups appear in both train and test: {leaked_groups[:5]}"
        )

    train_texts = set(data.loc[data["split"] == "train", "model_text"])
    test_texts = set(data.loc[data["split"] == "test", "model_text"])
    if train_texts & test_texts:
        raise ValueError("Identical model_text appears in both train and test")
    return data


def load_raw_row_count() -> int | None:
    """Read the audited raw row count from the preparation summary if present."""
    if not PREPARATION_SUMMARY_PATH.exists():
        return None
    payload = json.loads(PREPARATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    raw_rows = payload.get("raw_rows")
    return raw_rows if isinstance(raw_rows, int) else None


def evaluate_predictions(y_true, predictions) -> dict:
    labels = ["ham", "spam"]
    matrix = confusion_matrix(y_true, predictions, labels=labels)
    report = classification_report(
        y_true,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_spam": float(
            precision_score(y_true, predictions, pos_label="spam", zero_division=0)
        ),
        "recall_spam": float(
            recall_score(y_true, predictions, pos_label="spam", zero_division=0)
        ),
        "f1_spam": float(
            f1_score(y_true, predictions, pos_label="spam", zero_division=0)
        ),
        "precision_ham": float(
            precision_score(y_true, predictions, pos_label="ham", zero_division=0)
        ),
        "recall_ham": float(
            recall_score(y_true, predictions, pos_label="ham", zero_division=0)
        ),
        "f1_ham": float(
            f1_score(y_true, predictions, pos_label="ham", zero_division=0)
        ),
        "confusion_matrix": {
            "labels": labels,
            "matrix": matrix.tolist(),
            "tn_ham_as_ham": int(matrix[0, 0]),
            "fp_ham_as_spam": int(matrix[0, 1]),
            "fn_spam_as_ham": int(matrix[1, 0]),
            "tp_spam_as_spam": int(matrix[1, 1]),
        },
        "classification_report": report,
    }
    return metrics


def fit_and_evaluate(
    name: str,
    description: str,
    vectorizer,
    model,
    X_train: list[str],
    y_train: list[str],
    X_test: list[str],
    y_test: list[str],
) -> ModelResult:
    """Fit only on the training split, then transform/evaluate the test split."""
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)
    model.fit(X_train_features, y_train)
    predictions = model.predict(X_test_features).tolist()
    scores = None
    if hasattr(model, "decision_function"):
        scores = [float(value) for value in model.decision_function(X_test_features)]
    metrics = evaluate_predictions(y_test, predictions)
    metrics["n_features"] = int(X_train_features.shape[1])
    return ModelResult(
        name=name,
        description=description,
        model=model,
        vectorizer=vectorizer,
        predictions=predictions,
        decision_scores=scores,
        metrics=metrics,
    )


def make_char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
    )


def make_linear_svc(c_value: float) -> LinearSVC:
    return LinearSVC(
        C=c_value, class_weight="balanced", random_state=RANDOM_STATE
    )


def select_char_svc_c(
    X_train: list[str], y_train: list[str], groups_train: list[str]
) -> tuple[float, list[dict]]:
    """Choose regularisation C using grouped CV on the training data only."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    cv_results = []
    for c_value in C_GRID:
        fold_metrics = []
        for fit_index, validation_index in splitter.split(
            X_train, y_train, groups_train
        ):
            vectorizer = make_char_vectorizer()
            X_fit = vectorizer.fit_transform([X_train[i] for i in fit_index])
            X_validation = vectorizer.transform(
                [X_train[i] for i in validation_index]
            )
            model = make_linear_svc(c_value)
            y_fit = [y_train[i] for i in fit_index]
            y_validation = [y_train[i] for i in validation_index]
            model.fit(X_fit, y_fit)
            predictions = model.predict(X_validation)
            fold_metrics.append(
                {
                    "accuracy": float(accuracy_score(y_validation, predictions)),
                    "f1_spam": float(
                        f1_score(
                            y_validation,
                            predictions,
                            pos_label="spam",
                            zero_division=0,
                        )
                    ),
                }
            )
        cv_results.append(
            {
                "C": c_value,
                "accuracy_mean": sum(
                    item["accuracy"] for item in fold_metrics
                )
                / len(fold_metrics),
                "f1_spam_mean": sum(item["f1_spam"] for item in fold_metrics)
                / len(fold_metrics),
                "accuracy_std": float(
                    statistics.pstdev(
                        item["accuracy"] for item in fold_metrics
                    )
                ),
                "f1_spam_std": float(
                    statistics.pstdev(item["f1_spam"] for item in fold_metrics)
                ),
                "folds": fold_metrics,
            }
        )
    best = max(
        cv_results,
        key=lambda item: (item["f1_spam_mean"], item["accuracy_mean"]),
    )
    return float(best["C"]), cv_results


def plot_confusion_matrix(matrix, output_path: Path, title: str) -> None:
    labels = ["ham", "spam"]
    figure, axis = plt.subplots(figsize=(5.2, 4.2))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(labels)
    axis.set_yticklabels(labels)
    largest_value = max(max(row) for row in matrix)
    for row in range(2):
        for column in range(2):
            value = int(matrix[row][column])
            color = "white" if value > largest_value / 2 else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=color)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def print_model_summary(result: ModelResult) -> None:
    metrics = result.metrics
    print(f"\n{result.name}")
    print(f"  {result.description}")
    print(f"  Features: {metrics['n_features']}")
    print(
        f"  Accuracy: {metrics['accuracy']:.4f} | "
        f"Precision(spam): {metrics['precision_spam']:.4f} | "
        f"Recall(spam): {metrics['recall_spam']:.4f} | "
        f"F1(spam): {metrics['f1_spam']:.4f}"
    )


def interactive_predict(model, vectorizer) -> None:
    print("\nTest your own Persian SMS message (type 'quit' to exit).")
    while True:
        try:
            message = input("Enter an SMS message: ")
        except EOFError:
            break
        if message.strip().lower() == "quit":
            print("Goodbye!")
            break
        normalized = normalize_for_model(message)
        if not normalized:
            print("Message is empty after normalization; please enter text.")
            continue
        features = vectorizer.transform([normalized])
        prediction = model.predict(features)[0]
        if hasattr(model, "decision_function"):
            score = float(model.decision_function(features)[0])
            print(f"Prediction: {prediction} (decision score {score:+.3f}; >0 = spam)")
        else:
            print(f"Prediction: {prediction}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-interactive",
        action="store_true",
        help="Evaluate only; do not start the custom-message prompt.",
    )
    args = parser.parse_args()

    try:
        data = load_prepared_data(DATA_PATH)
    except (FileNotFoundError, ValueError) as error:
        print(error)
        sys.exit(1)

    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    X_train = train["model_text"].tolist()
    y_train = train["label"].tolist()
    groups_train = train["group_id"].tolist()
    X_test = test["model_text"].tolist()
    y_test = test["label"].tolist()

    print("Persian SMS Spam Detection - audited Zenodo PSSC v0.3 view")
    print("=" * 66)
    print(
        f"Train rows: {len(train)} (ham {(train['label'] == 'ham').sum()}, "
        f"spam {(train['label'] == 'spam').sum()})"
    )
    print(
        f"Test rows:  {len(test)} (ham {(test['label'] == 'ham').sum()}, "
        f"spam {(test['label'] == 'spam').sum()})"
    )
    print(
        "Readiness checks: "
        f"{train['source_id'].nunique()} unique train IDs, "
        f"{test['source_id'].nunique()} unique test IDs, "
        f"overlapping groups = {len(set(train['group_id']) & set(test['group_id']))}"
    )

    # Choose regularisation for the char n-gram model on training data only.
    best_c, cv_results = select_char_svc_c(X_train, y_train, groups_train)
    print("\nGrouped CV on training data for LinearSVC char TF-IDF C:")
    for item in cv_results:
        print(
            f"  C={item['C']:<4} mean accuracy={item['accuracy_mean']:.4f} "
            f"mean F1(spam)={item['f1_spam_mean']:.4f}"
        )
    print(f"Selected C={best_c}")

    results = [
        fit_and_evaluate(
            "MultinomialNB_word_counts",
            "Multinomial Naive Bayes with word count features (baseline)",
            CountVectorizer(),
            MultinomialNB(),
            X_train,
            y_train,
            X_test,
            y_test,
        ),
        fit_and_evaluate(
            "LinearSVC_word_tfidf",
            "Linear SVC with word 1-2 gram TF-IDF features",
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            make_linear_svc(1.0),
            X_train,
            y_train,
            X_test,
            y_test,
        ),
        fit_and_evaluate(
            "LinearSVC_char_tfidf",
            "Linear SVC with char_wb 2-5 gram TF-IDF features (selected)",
            make_char_vectorizer(),
            make_linear_svc(best_c),
            X_train,
            y_train,
            X_test,
            y_test,
        ),
    ]

    # Mark the selected model (char n-gram SVC).  It uses only training data
    # for hyperparameter selection and is evaluated on the fixed test fold.
    selected = results[-1]
    selected.is_selected = True

    print("\nModel comparison on the fixed grouped test split (n={}):".format(len(test)))
    print(
        f"{'Model':<26} {'Accuracy':>9} {'Precision':>10} "
        f"{'Recall':>8} {'F1(spam)':>9} {'Dim':>7}"
    )
    for result in results:
        m = result.metrics
        marker = "*" if result.is_selected else " "
        print(
            f"{marker}{result.name:<25} {m['accuracy']:>9.4f} {m['precision_spam']:>10.4f} "
            f"{m['recall_spam']:>8.4f} {m['f1_spam']:>9.4f} {m['n_features']:>7}"
        )

    print_model_summary(selected)
    matrix = selected.metrics["confusion_matrix"]["matrix"]
    print("\nSelected model confusion matrix (rows = actual, columns = predicted)")
    print("              Predicted ham   Predicted spam")
    print(f"Actual ham    {matrix[0][0]:>13}   {matrix[0][1]:>14}")
    print(f"Actual spam   {matrix[1][0]:>13}   {matrix[1][1]:>14}")
    print("\nClassification report (selected model):")
    print(
        classification_report(
            y_test,
            selected.predictions,
            labels=["ham", "spam"],
            digits=4,
            zero_division=0,
        )
    )

    # Misclassified test examples for qualitative discussion.
    misclassified = [
        index
        for index, (actual, predicted) in enumerate(zip(y_test, selected.predictions))
        if actual != predicted
    ]
    print(f"Misclassified test messages: {len(misclassified)}")
    for index in misclassified[:8]:
        preview = " ".join(test.loc[index, "raw_text"].split())
        if len(preview) > 110:
            preview = preview[:107] + "..."
        score = (
            f" score={selected.decision_scores[index]:+.3f}"
            if selected.decision_scores is not None
            else ""
        )
        print(
            f"  {test.loc[index, 'source_id']}: actual={y_test[index]} "
            f"predicted={selected.predictions[index]}{score} | {preview}"
        )

    # Save reproducible artefacts.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_rows = []
    for result in results:
        m = result.metrics
        comparison_rows.append(
            {
                "model": result.name,
                "description": result.description,
                "selected": result.is_selected,
                "n_features": m["n_features"],
                "accuracy": round(m["accuracy"], 4),
                "precision_spam": round(m["precision_spam"], 4),
                "recall_spam": round(m["recall_spam"], 4),
                "f1_spam": round(m["f1_spam"], 4),
                "precision_ham": round(m["precision_ham"], 4),
                "recall_ham": round(m["recall_ham"], 4),
                "f1_ham": round(m["f1_ham"], 4),
                "test_ham_as_ham": m["confusion_matrix"]["tn_ham_as_ham"],
                "test_ham_as_spam": m["confusion_matrix"]["fp_ham_as_spam"],
                "test_spam_as_ham": m["confusion_matrix"]["fn_spam_as_ham"],
                "test_spam_as_spam": m["confusion_matrix"]["tp_spam_as_spam"],
            }
        )
    pd.DataFrame(comparison_rows).to_csv(COMPARISON_PATH, index=False)

    prediction_rows = []
    for index in range(len(test)):
        prediction_rows.append(
            {
                "source_id": test.loc[index, "source_id"],
                "group_id": test.loc[index, "group_id"],
                "true_label": y_test[index],
                "predicted_label": selected.predictions[index],
                "decision_score": (
                    round(selected.decision_scores[index], 6)
                    if selected.decision_scores is not None
                    else ""
                ),
                "correct": y_test[index] == selected.predictions[index],
            }
        )
    pd.DataFrame(prediction_rows).to_csv(PREDICTIONS_PATH, index=False)

    metrics_payload = {
        "dataset": {
            "source": "Zenodo PSSC v0.3",
            "prepared_file": str(DATA_PATH.relative_to(BASE_DIR)),
            "raw_rows": load_raw_row_count(),
            "modelling_rows": len(data),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_label_counts": {
                "ham": int((train["label"] == "ham").sum()),
                "spam": int((train["label"] == "spam").sum()),
            },
            "test_label_counts": {
                "ham": int((test["label"] == "ham").sum()),
                "spam": int((test["label"] == "spam").sum()),
            },
            "groups_total": int(data["group_id"].nunique()),
            "split_method": (
                "StratifiedGroupKFold(n_splits=5, random_state=42), "
                "fold 0 held out as test in prepare_persian.py"
            ),
            "license_note": (
                "Source declares no explicit license; local academic analysis "
                "pending permission; do not redistribute raw messages."
            ),
        },
        "grouped_cv_char_svc": cv_results,
        "selected_model": selected.name,
        "selected_char_svc_C": best_c,
        "models": {
            result.name: {
                "description": result.description,
                "selected": result.is_selected,
                **result.metrics,
            }
            for result in results
        },
        "misclassified_test_ids": [
            test.loc[index, "source_id"] for index in misclassified
        ],
    }
    METRICS_PATH.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    plot_confusion_matrix(
        matrix,
        CONFUSION_MATRIX_PATH,
        "Persian SMS Confusion Matrix (LinearSVC, char TF-IDF)",
    )
    print(f"\nSaved metrics to: {METRICS_PATH}")
    print(f"Saved model comparison to: {COMPARISON_PATH}")
    print(f"Saved test predictions to: {PREDICTIONS_PATH}")
    print(f"Saved confusion matrix image to: {CONFUSION_MATRIX_PATH}")

    if not args.no_interactive:
        interactive_predict(selected.model, selected.vectorizer)


if __name__ == "__main__":
    main()
