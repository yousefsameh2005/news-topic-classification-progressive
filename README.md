# News Topic Classification — Progressive Approach

A comparative study of three text classification approaches applied to the same task: classifying news articles into 4 categories (World, Sports, Business, Sci/Tech) using the AG News dataset.

## Project Goal

This project demonstrates a progressive understanding of NLP techniques by solving the same classification problem three times, using increasingly sophisticated methods:

1. **TF-IDF + Logistic Regression** — classical ML baseline
2. **LSTM (from scratch)** — sequence-aware deep learning
3. **BERT (fine-tuned)** — transfer learning with a pre-trained transformer

The goal is not just to build working models, but to understand *why* each approach performs the way it does.

## Dataset

[AG News Classification Dataset](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
- 120,000 training samples, 7,600 test samples
- 4 balanced classes: World, Sports, Business, Sci/Tech
- Each sample combines article title + description

## Results

| Stage | Model | Accuracy | Macro F1 | Training Data |
|---|---|---|---|---|
| 1 | TF-IDF + Logistic Regression | 90.4% | 0.90 | 120,000 samples |
| 2 | LSTM (from scratch) | 89.9% | 0.90 | 120,000 samples |
| 3 | BERT (bert-base-uncased, fine-tuned) | 89.75% | 0.90 | 3,000 samples (1 epoch) |

## Analysis

All three approaches converge around ~90% accuracy, which initially looks like "no improvement" — but the comparison reveals something more useful than a single accuracy number.

**Why the gap is small:** AG News categories have strong lexical signals (e.g. "match", "goal" → Sports; "stocks", "shares" → Business). Even a simple bag-of-words representation captures most of the signal needed, which limits how much benefit sequence models or contextual embeddings can add on this specific dataset.

**The real story is data efficiency, not raw accuracy.** BERT reached 89.75% using only 3,000 training samples (2.5% of the full dataset) and a single epoch, while TF-IDF and LSTM needed the full 120,000 samples to reach a similar score. This is the practical value of transfer learning: BERT already encodes general language understanding from pre-training, so fine-tuning needs far less task-specific data.

**LSTM did not outperform TF-IDF.** This is an expected and informative result, not a failure: added model complexity only helps when a task requires deeper contextual or sequential understanding (e.g. sentiment with negation, sarcasm). For topic classification driven by distinctive vocabulary, that extra capacity brings limited benefit.

## Project Structure
news-topic-classification-progressive/

├── data/                          # train.csv, test.csv (AG News)

├── notebooks/

│   ├── 01_tfidf_logistic_regression.ipynb

│   ├── 02_lstm.ipynb

│   └── 03_bert_finetuning.ipynb

├── models/                        # saved BERT checkpoint

├── results/                       # JSON metrics per stage

├── requirements.txt

└── README.md

## Tech Stack

- **Classical ML:** scikit-learn (TF-IDF, Logistic Regression)
- **Deep Learning:** TensorFlow/Keras (Embedding + LSTM)
- **Transformers:** Hugging Face Transformers, PyTorch (BERT fine-tuning)
- **Data:** pandas, numpy

## How to Run

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Run notebooks in order (01 → 02 → 03) inside the `notebooks/` folder.

## Key Takeaway

Model complexity should match the task's actual difficulty. For lexically distinctive classification tasks like news topic categorization, a well-tuned classical baseline can match deep learning approaches — but transformer-based transfer learning still wins decisively when labeled data is scarce.