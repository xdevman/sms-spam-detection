"""SMS Spam Detection using Multinomial Naive Bayes and scikit-learn."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "SMSSpamCollection"
CONFUSION_MATRIX_PATH = BASE_DIR / "confusion_matrix.png"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_dataset(file_path):
    """Load the SMS dataset into a Pandas DataFrame and clean invalid rows."""
    # QUOTE_NONE is needed because some SMS messages contain double quotes.
    data = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        quoting=csv.QUOTE_NONE,
    )

    # Remove rows with missing values, invalid labels, or empty messages.
    data = data.dropna()
    data["label"] = data["label"].str.strip().str.lower()
    data["message"] = data["message"].str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    data = data[data["message"] != ""]

    return data.reset_index(drop=True)


def explore_data(data):
    """Show basic information about the dataset."""
    print(f"\nDataset shape: {data.shape[0]} rows, {data.shape[1]} columns")
    print("\nFirst 5 messages:")
    print(data.head())
    print("\nMessages per class:")
    print(data["label"].value_counts())


def show_evaluation(y_test, predictions):
    """Print evaluation metrics and return the confusion matrix."""
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label="spam")
    recall = recall_score(y_test, predictions, pos_label="spam")
    f1 = f1_score(y_test, predictions, pos_label="spam")
    matrix = confusion_matrix(y_test, predictions, labels=["ham", "spam"])

    print("\nEvaluation Results")
    print("-" * 40)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion Matrix (rows = actual, columns = predicted)")
    print("            Predicted ham   Predicted spam")
    print(f"Actual ham  {matrix[0][0]:>13}   {matrix[0][1]:>14}")
    print(f"Actual spam {matrix[1][0]:>13}   {matrix[1][1]:>14}")

    print("\nClassification Report")
    print(classification_report(y_test, predictions, digits=4))

    return matrix


def plot_confusion_matrix(matrix, output_path):
    """Save the confusion matrix as an image using Matplotlib."""
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)

    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(["ham", "spam"])
    axis.set_yticklabels(["ham", "spam"])

    largest_value = matrix.max()
    for row in range(2):
        for column in range(2):
            value = matrix[row][column]
            # Use white text on dark cells so the number stays readable.
            text_color = "white" if value > largest_value / 2 else "black"
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                color=text_color,
            )

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def predict_custom_messages(model, vectorizer):
    """Let the user type messages and see the model's predictions."""
    print("\nTest your own SMS message (type 'quit' to exit).")

    while True:
        try:
            message = input("Enter an SMS message: ")
        except EOFError:
            break

        if message.strip().lower() == "quit":
            print("Goodbye!")
            break

        if message.strip() == "":
            continue

        message_counts = vectorizer.transform([message])
        prediction = model.predict(message_counts)[0]
        print(f"Prediction: {prediction}")


def main():
    print("SMS Spam Detection with Multinomial Naive Bayes")
    print("=" * 48)

    if not DATASET_PATH.exists():
        print(f"Dataset file not found: {DATASET_PATH}")
        print("Please put SMSSpamCollection inside the dataset folder.")
        sys.exit(1)

    data = load_dataset(DATASET_PATH)
    explore_data(data)

    # Split the data into 80% training and 20% testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        data["message"],
        data["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print(f"\nTraining messages: {len(X_train)}")
    print(f"Testing messages:  {len(X_test)}")

    # Convert messages into word counts.
    # Fit only on the training data to avoid data leakage.
    vectorizer = CountVectorizer()
    X_train_counts = vectorizer.fit_transform(X_train)
    X_test_counts = vectorizer.transform(X_test)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)} words")

    # Train the model and make predictions on the test set.
    model = MultinomialNB()
    model.fit(X_train_counts, y_train)
    predictions = model.predict(X_test_counts)

    matrix = show_evaluation(y_test, predictions)

    plot_confusion_matrix(matrix, CONFUSION_MATRIX_PATH)
    print(f"Confusion matrix image saved to: {CONFUSION_MATRIX_PATH}")

    predict_custom_messages(model, vectorizer)


if __name__ == "__main__":
    main()
