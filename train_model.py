
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from preprocess import clean_text

# Load dataset
DATA_PATH = "dataset/customer_reviews.csv"

df = pd.read_csv(DATA_PATH)

# Check required columns
required_columns = {"review", "sentiment"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain review and sentiment columns.")

# Remove missing values
df = df.dropna(subset=["review", "sentiment"]).copy()

# Clean data
df["review"] = df["review"].astype(str).apply(clean_text)
df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

# Remove empty reviews
df = df[df["review"] != ""]

# Normalize sentiment labels
label_mapping = {
    "positive": "Positive",
    "negative": "Negative",
    "neutral": "Neutral"
}

df["sentiment"] = df["sentiment"].map(label_mapping)
df = df.dropna(subset=["sentiment"])

# Check dataset
print("Dataset shape:", df.shape)
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

if df["sentiment"].nunique() < 2:
    raise ValueError("At least two sentiment classes are required.")

if df["sentiment"].value_counts().min() < 2:
    raise ValueError("Each sentiment class needs at least two samples.")

# Features and target
X = df["review"]
y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Machine learning algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC()
}

results = []
best_score = -1
best_model = None
best_model_name = ""

# Train and compare models
for name, classifier in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1 Score": f1
    })

    print(f"\n{name}")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print(classification_report(y_test, predictions, zero_division=0))

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_model_name = name

# Display comparison
results_df = pd.DataFrame(results)
print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Save best model
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/sentiment_model.pkl")

print("\nBest Model:", best_model_name)
print("Best Macro F1:", round(best_score, 4))
print("Model saved successfully!")
