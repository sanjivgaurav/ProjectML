# 🧠 Sentiment Analysis Using Transformers

> A deep learning project for classifying text sentiment using state-of-the-art Transformer models (BERT, RoBERTa, DistilBERT).

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements **sentiment analysis** — the task of identifying emotional tone (positive, negative, or neutral) in text — using pre-trained **Transformer models** fine-tuned on labeled datasets.

Transformer-based models like BERT and RoBERTa have set state-of-the-art benchmarks on NLP tasks. This project leverages the [Hugging Face 🤗 Transformers](https://huggingface.co/transformers/) library to fine-tune these models on sentiment classification datasets such as IMDb, SST-2, or custom corpora.

---

## ✨ Features

- Fine-tuning of pre-trained Transformer models (BERT, RoBERTa, DistilBERT)
- Support for binary (Positive/Negative) and multi-class (Positive/Negative/Neutral) classification
- Training pipeline with early stopping and learning rate scheduling
- Evaluation metrics: Accuracy, F1-Score, Precision, Recall, Confusion Matrix
- Inference script for single-sentence and batch prediction
- Modular and extensible codebase

---

## 📁 Project Structure

```
ProjectML/
│
├── data/
│   ├── raw/                   # Raw dataset files
│   ├── processed/             # Preprocessed and tokenized data
│   └── sample.csv             # Sample input for quick testing
│
├── models/
│   └── saved_model/           # Fine-tuned model checkpoints
│
├── notebooks/
│   ├── EDA.ipynb              # Exploratory Data Analysis
│   └── Training.ipynb         # Model training walkthrough
│
├── src/
│   ├── data_preprocessing.py  # Tokenization and dataset preparation
│   ├── model.py               # Model definition and configuration
│   ├── train.py               # Training loop
│   ├── evaluate.py            # Evaluation metrics and reporting
│   └── predict.py             # Inference on new data
│
├── requirements.txt
├── config.yaml                # Hyperparameter configuration
└── README.md
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.8+
- pip or conda
- GPU recommended (CUDA 11.x+)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/sanjivgaurav/ProjectML.git
cd ProjectML

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Key Dependencies

```txt
torch>=2.0.0
transformers>=4.35.0
datasets>=2.14.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
```

---

## 📊 Dataset

This project supports the following datasets out of the box:

| Dataset | Classes | Size | Source |
|---------|---------|------|--------|
| IMDb Movie Reviews | Binary (Pos/Neg) | 50,000 | [Hugging Face](https://huggingface.co/datasets/imdb) |
| SST-2 (Stanford Sentiment Treebank) | Binary | 67,349 | [Hugging Face](https://huggingface.co/datasets/glue) |
| Twitter Sentiment | 3-class | Custom | — |

To use a custom dataset, provide a CSV file with the following format:

```csv
text,label
"This movie was amazing!",positive
"Terrible experience, would not recommend.",negative
"It was okay, nothing special.",neutral
```

---

## 🏗️ Model Architecture

This project uses pre-trained **encoder-only Transformer** models and adds a classification head on top:

```
Input Text
    │
    ▼
[Tokenizer] → Token IDs + Attention Mask
    │
    ▼
[Pre-trained Transformer Encoder]
 (BERT / RoBERTa / DistilBERT)
    │
    ▼
[CLS] Token Representation
    │
    ▼
[Dropout → Linear Layer]
    │
    ▼
Sentiment Class (Positive / Negative / Neutral)
```

### Supported Models

| Model | Parameters | Notes |
|-------|-----------|-------|
| `bert-base-uncased` | 110M | Strong baseline |
| `roberta-base` | 125M | Better on noisy text |
| `distilbert-base-uncased` | 66M | Faster, lighter |

---

## 🚀 Training

Update `config.yaml` with your desired settings:

```yaml
model_name: bert-base-uncased
num_labels: 2
max_seq_length: 128
batch_size: 32
learning_rate: 2e-5
num_epochs: 5
warmup_steps: 500
weight_decay: 0.01
output_dir: ./models/saved_model
```

Then run training:

```bash
python src/train.py --config config.yaml
```

The training script includes:
- AdamW optimizer with linear warmup
- Early stopping based on validation loss
- Model checkpoint saving at best epoch

---

## 📈 Evaluation

```bash
python src/evaluate.py \
  --model_dir ./models/saved_model \
  --test_data ./data/processed/test.csv
```

Outputs include:
- Accuracy and weighted F1-Score
- Per-class Precision and Recall
- Confusion Matrix visualization
- Classification report (saved to `results/`)

---

## 🔍 Inference

### Single Sentence

```python
from src.predict import SentimentPredictor

predictor = SentimentPredictor(model_dir="./models/saved_model")

result = predictor.predict("The product exceeded all my expectations!")
# Output: {'label': 'positive', 'confidence': 0.987}
```

### Batch Prediction

```bash
python src/predict.py \
  --input ./data/sample.csv \
  --output ./results/predictions.csv
```

---

## 📊 Results

| Model | Dataset | Accuracy | F1-Score |
|-------|---------|----------|----------|
| BERT-base | IMDb | 93.4% | 0.934 |
| RoBERTa-base | IMDb | 95.1% | 0.951 |
| DistilBERT | IMDb | 91.8% | 0.917 |

> Results may vary based on hyperparameter tuning and hardware.

---

## 🛠️ Tech Stack

- **Language**: Python 3.8+
- **Deep Learning**: PyTorch
- **NLP Library**: Hugging Face Transformers, Datasets
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Experiment Tracking**: (Optional) Weights & Biases / MLflow

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

Please ensure your code follows PEP8 style guidelines and includes appropriate docstrings.

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

## 🙋 Author

**Sanjiv Gaurav**  
GitHub: [@sanjivgaurav](https://github.com/sanjivgaurav)

---

*If you find this project useful, please consider giving it a ⭐ on GitHub!*
