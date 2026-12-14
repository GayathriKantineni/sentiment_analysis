import csv
import os

from datasets import load_dataset


DATASET_URL = (
    "https://huggingface.co/datasets/mteb/amazon_reviews_multi/"
    "resolve/main/en"
)
DATA_FILES = {
    split: f"{DATASET_URL}/{split}.jsonl"
    for split in ("train", "validation", "test")
}
SENTIMENT_BY_LABEL = {
    0: "Negative",
    1: "Negative",
    2: "Neutral",
    3: "Positive",
    4: "Positive",
}

os.makedirs("dataset", exist_ok=True)

dataset = load_dataset("json", data_files=DATA_FILES, streaming=True)

for split, rows in dataset.items():
    filename = (
        "customer_reviews.csv"
        if split == "train"
        else f"customer_reviews_{split}.csv"
    )
    output_path = os.path.join("dataset", filename)
    row_count = 0

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["review", "sentiment"])
        writer.writeheader()

        for row in rows:
            label = row["label"]
            if label not in SENTIMENT_BY_LABEL:
                raise ValueError(f"Unexpected sentiment label: {label}")

            writer.writerow(
                {
                    "review": row["text"],
                    "sentiment": SENTIMENT_BY_LABEL[label],
                }
            )
            row_count += 1

    if row_count == 0:
        raise ValueError(f"The {split} split contained no reviews.")

    print(f"{split} dataset saved to {output_path}: {row_count} reviews")

print("Dataset downloaded successfully!")
