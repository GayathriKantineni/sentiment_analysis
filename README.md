# Customer Sentiment Analysis

Run `python download_dataset.py` to download the English Amazon Reviews Multi
dataset from [Hugging Face](https://huggingface.co/datasets/mteb/amazon_reviews_multi).
The training split is saved as `dataset/customer_reviews.csv`, which is used by
`train_model.py`; validation and test splits are saved separately.

The source dataset's loader states that its terms permit academic research use
only and prohibit commercial use. Review the dataset terms before reuse.
