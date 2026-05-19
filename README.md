# PoliGraphX 🗳️

> **Political Polarization Analysis of Twitter/X Data using Deep Learning, Sentiment Analysis, and Network Graph Theory**

PoliGraphX is an end-to-end deep learning pipeline that classifies the political ideology of tweets (Left / Right / Neutral), analyzes their sentiment, maps social interaction networks, and quantifies political polarization. The project is structured across five Colab notebooks — each handling a distinct stage of the pipeline.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Notebooks](#notebooks)
- [Dataset](#dataset)
- [Models](#models)
- [Results](#results)
- [Outputs](#outputs)
- [Setup & Usage](#setup--usage)
- [Requirements](#requirements)
- [Project Structure](#project-structure)

---

## Project Overview

PoliGraphX answers a core research question: **Can we detect political polarization in social media at scale using NLP and graph analysis?**

The pipeline:
1. Builds a balanced, labeled dataset of Left / Right / Neutral tweets
2. Fine-tunes three transformer models (BERT, RoBERTa, DistilBERT) for ideology classification
3. Runs multi-method sentiment analysis (VADER, TextBlob, RoBERTa)
4. Constructs a social interaction graph from mentions and retweets, and detects echo chambers via community detection
5. Produces a polarization dashboard with rich visualizations

---

## Pipeline Architecture

```
Raw Tweets (CSV)
       │
       ▼
┌─────────────────────────────────┐
│  Notebook 1: Data Preparation   │
│  - Senator tweets (HuggingFace) │
│  - Zero-shot labeling (BART)    │
│  - Train / Val / Test splits    │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Notebook 2: Model Training     │
│  - BERT, RoBERTa, DistilBERT   │
│  - Fine-tuning + evaluation     │
│  - Comparison charts            │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Notebook 3: Sentiment Analysis │
│  - VADER, TextBlob, RoBERTa    │
│  - Sentiment by ideology        │
│  - Word clouds                  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Notebook 4: Network Analysis   │
│  - Graph from mentions/retweets │
│  - PageRank, community detection│
│  - Echo chamber quantification  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Notebook 5: Polarization Dash  │
│  - Multi-method polarization    │
│  - Engagement analysis          │
│  - Final dashboard              │
└─────────────────────────────────┘
```

---

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 1 | `DL_project_PoligraphX_1.ipynb` | **Data Preparation** — Loads senator tweets from HuggingFace, applies zero-shot classification (`facebook/bart-large-mnli`) to auto-label neutral tweets from a custom dataset, and creates stratified 80/10/10 train-val-test splits |
| 2 | `DL_project_PoligraphX_2.ipynb` | **Model Training** — Fine-tunes BERT, RoBERTa, and DistilBERT on the ideology classification task (Left vs Right), with early stopping, evaluation metrics, and comparison bar charts |
| 3 | `DL_project_PoligraphX_3.ipynb` | **Sentiment Analysis** — Runs three sentiment methods (VADER, TextBlob, `cardiffnlp/twitter-roberta-base-sentiment-latest`) on all tweets and visualizes sentiment distributions by ideology, over time, and as word clouds |
| 4 | `DL_project_PoligraphX_4.ipynb` | **Network Analysis** — Builds a directed interaction graph from mention and retweet relationships, computes PageRank and degree centrality, runs Louvain community detection, and quantifies echo chamber formation |
| 5 | `DL_project_PoligraphX_5.ipynb` | **Polarization Dashboard** — Aggregates all results into a final dark-themed dashboard: ideology distribution, sentiment comparison across methods, engagement analysis, polarization scores over time, and a heatmap |

---

## Dataset

### Sources
- **Senator Tweets** — `m-newhauser/senator-tweets` from HuggingFace. Democrat tweets → `Left`, Republican tweets → `Right`
- **Custom Tweets** — A personal `cleaned_tweets.csv` dataset, auto-labeled using zero-shot classification with `facebook/bart-large-mnli`

### Class Balance

| Class   | Count |
|---------|-------|
| Left    | 1,200 |
| Right   | 1,200 |
| Neutral | 800   |
| **Total** | **3,200** |

### Splits
- Train: 80%
- Validation: 10%
- Test: 10%
- Stratified by ideology label

---

## Models

### Ideology Classification (Notebook 2)

| Model | Base Checkpoint | Max Length | Batch Size | Epochs | LR |
|-------|----------------|------------|------------|--------|-----|
| BERT | `bert-base-uncased` | 128 | 32 | 4 | 2e-5 |
| RoBERTa | `roberta-base` | 128 | 32 | 4 | 2e-5 |
| DistilBERT | `distilbert-base-uncased` | 128 | 32 | 4 | 2e-5 |

All models use:
- Weight decay: 0.01
- Warmup ratio: 0.1
- Mixed precision (fp16)
- Early stopping (patience = 2) on macro F1

### Sentiment Analysis (Notebook 3)

| Method | Model/Library |
|--------|--------------|
| VADER | `vaderSentiment` (rule-based) |
| TextBlob | `textblob` (lexicon-based) |
| RoBERTa | `cardiffnlp/twitter-roberta-base-sentiment-latest` |

Final sentiment is determined by **majority vote** across all three methods.

---

## Results

### Ideology Classification (Test Set)

| Model | Accuracy | F1 (Macro) | Precision | Recall | Train Time |
|-------|----------|------------|-----------|--------|------------|
| BERT | 0.825 | 0.8249 | 0.8254 | 0.8250 | ~2.6 min |
| RoBERTa | 0.830 | 0.8300 | 0.8300 | 0.8300 | ~3.4 min |
| DistilBERT | 0.830 | 0.8300 | 0.8300 | 0.8300 | ~1.6 min |

> DistilBERT achieves the best speed-to-accuracy trade-off at ~1.6 min training time with accuracy matching RoBERTa.

### Network Analysis (Notebook 4)
- Graph built from mention + retweet edges across all users
- **Louvain modularity** score computed for community quality
- **PageRank** used to identify the most influential users per ideology
- Echo chamber index: ratio of same-ideology interactions vs. cross-ideology interactions

---

## Outputs

All outputs are saved to `PoliGraphX/outputs/` on Google Drive:

| File | Description |
|------|-------------|
| `graph3_sentiment_distribution.png` | Sentiment split (Positive/Negative) by ideology for each method |
| `graph4_sentiment_over_time.png` | Monthly positive sentiment trend per ideology |
| `graph5_wordclouds.png` | Word clouds for Left/Right × Positive/Negative |
| `network_metrics.csv` | Per-user PageRank, degree, and ideology |
| `network_summary.csv` | Graph-level summary stats |
| `graph11_dashboard.png` | Final polarization dashboard (dark theme) |

---

## Setup & Usage

### Prerequisites
- Google Colab (T4 GPU recommended)
- Google Drive with folder `MyDrive/PoliGraphX/`
- Your own `cleaned_tweets.csv` placed in that Drive folder (see [Dataset](#dataset))

### Running Order

Run notebooks **in sequence**:

```
Notebook 1 → Notebook 2 → Notebook 3 → Notebook 4 → Notebook 5
```

Each notebook saves intermediate outputs (CSVs, models) to Google Drive, which the next notebook reads.

### Drive Folder Structure Expected

```
MyDrive/
└── PoliGraphX/
    ├── cleaned_tweets.csv          ← Your raw tweets input
    ├── splits/
    │   ├── train.csv               ← Generated by Notebook 1
    │   ├── val.csv
    │   └── test.csv
    ├── models/
    │   ├── bert/                   ← Saved by Notebook 2
    │   ├── roberta/
    │   └── distilbert/
    ├── tweets_labeled.csv          ← Generated by Notebook 2
    ├── tweets_sentiment_labeled.csv ← Generated by Notebook 3
    └── outputs/                    ← Graphs and CSVs from Notebooks 3-5
```

---

## Requirements

```
transformers
datasets
accelerate
torch
scikit-learn
pandas
numpy
matplotlib
seaborn
vaderSentiment
textblob
wordcloud
networkx
python-louvain
scipy
```

Install in Colab with:
```bash
pip install transformers datasets accelerate scikit-learn seaborn \
            vaderSentiment textblob wordcloud networkx python-louvain scipy -q
```

---

## Project Structure

```
PoliGraphX/
├── DL_project_PoligraphX_1.ipynb   # Data preparation & labeling
├── DL_project_PoligraphX_2.ipynb   # Model training & evaluation
├── DL_project_PoligraphX_3.ipynb   # Sentiment analysis
├── DL_project_PoligraphX_4.ipynb   # Network & echo chamber analysis
├── DL_project_PoligraphX_5.ipynb   # Polarization dashboard
└── README.md
```

---

## Key Technical Highlights

- **Zero-shot labeling** with `facebook/bart-large-mnli` to bootstrap a Neutral class without manual annotation
- **Multi-model ensemble** for sentiment: rule-based (VADER), lexicon-based (TextBlob), and transformer-based (RoBERTa) with majority voting
- **Graph analytics** using NetworkX: directed interaction graph, PageRank centrality, Louvain community detection, and echo chamber quantification
- **Stratified splits** to maintain class balance across train/val/test
- **GPU-optimized inference** with batched processing and mixed-precision training (fp16)

---

