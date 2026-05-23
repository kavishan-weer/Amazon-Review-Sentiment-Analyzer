# 🔍 Amazon Review Sentiment Analyzer

> A modular, end-to-end machine learning pipeline that classifies Amazon product reviews as **Positive** or **Negative** using Natural Language Processing and Logistic Regression.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

---

## 📖 Overview

The **Amazon Review Sentiment Analyzer** is a complete machine learning project that processes raw Amazon Fine Food Reviews and predicts whether a review expresses a positive or negative sentiment. The system leverages **TF-IDF** (Term Frequency–Inverse Document Frequency) for feature extraction and **Logistic Regression** for classification.

The project follows a clean, modular architecture where each stage of the pipeline — data loading, text preprocessing, feature engineering, model training, and prediction — is encapsulated in its own module. This design promotes testability, reusability, and ease of maintenance.

Built as a command-line application, the tool supports both **batch training** on large datasets and **real-time prediction** on individual reviews, making it suitable for both experimentation and integration into larger systems.

---

## ✨ Features

- 🏗️ **Modular Architecture** — Clean separation of concerns across dedicated modules
- 🖥️ **CLI Interface** — Easy-to-use command-line interface with `train` and `predict` subcommands
- 💾 **Model Persistence** — Save and load trained models and vectorizers for reuse
- 📊 **Comprehensive Evaluation** — Accuracy metrics and full classification reports
- 🧹 **Text Preprocessing** — Robust text cleaning and normalisation pipeline
- 📝 **Logging** — Detailed, configurable logging throughout the pipeline
- ⚙️ **Configurable** — Centralised configuration for all hyperparameters and paths
- 🎯 **High-Level Prediction API** — Simple `ReviewPredictor` class for integration

---

## 🏛️ Architecture

```mermaid
flowchart LR
    A["📂 Data Loading"] --> B["✅ Validation"]
    B --> C["🧹 Cleaning"]
    C --> D["🏷️ Sampling &\nLabelling"]
    D --> E["📝 Text\nPreprocessing"]
    E --> F["🔢 TF-IDF\nVectorisation"]
    F --> G["🤖 Model\nTraining"]
    G --> H["📊 Evaluation"]
    H --> I["💾 Save Model"]

    J["📨 New Review"] --> K["📝 Preprocess"]
    K --> L["🔢 Vectorise"]
    L --> M["🤖 Predict"]
    M --> N["😊 / 😡\nResult"]

    style A fill:#4CAF50,color:#fff
    style G fill:#2196F3,color:#fff
    style H fill:#FF9800,color:#fff
    style I fill:#9C27B0,color:#fff
    style N fill:#E91E63,color:#fff
```

---

## 📁 Project Structure

```
Analyzer/
├── 📄 main.py                  # CLI entry point (train & predict commands)
├── 📄 config.py                # Centralised configuration (paths, hyperparams)
├── 📄 requirements.txt         # Python dependencies
├── 📄 README.md                # Project documentation (you are here)
│
├── 📂 src/                     # Core source modules
│   ├── 📄 data_loader.py       # Dataset loading, validation & sampling
│   ├── 📄 preprocessor.py      # Text cleaning & normalisation
│   ├── 📄 feature_engineer.py  # TF-IDF vectorisation
│   ├── 📄 model.py             # Logistic Regression model wrapper
│   └── 📄 predictor.py         # High-level prediction interface
│
├── 📂 utils/                   # Utility modules
│   └── 📄 logger.py            # Logging configuration
│
├── 📂 models/                  # Saved model artefacts (generated)
│   ├── 📄 sentiment_model.joblib
│   └── 📄 tfidf_vectorizer.joblib
│
└── 📄 Reviews.csv              # Amazon Fine Food Reviews dataset
```

---

## 🚀 Getting Started

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python      | 3.8+    |
| pip         | latest  |

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/kavishanweer/Amazon-Review-Sentiment-Analyzer.git

# 2. Navigate to the project directory
cd Analyzer

# 3. Install dependencies
pip install -r requirements.txt
```

### ⚡ Quick Start

**Train the model:**

```bash
python main.py train --data Reviews.csv
```

**Predict sentiment:**

```bash
python main.py predict --review "This product is amazing and I love it!"
```

---

## 📋 Usage Examples

### 🏋️ Training the Model

Train with default settings:

```bash
python main.py train
```

Train with a custom dataset and sample size:

```bash
python main.py train --data path/to/Reviews.csv --sample-size 50000
```

**Expected output:**

```
✅ Model Accuracy: 0.9235

📊 Classification Report:
              precision    recall  f1-score   support

    Negative       0.89      0.88      0.88      4521
    Positive       0.94      0.95      0.95      9479

    accuracy                           0.92     14000
   macro avg       0.92      0.91      0.92     14000
weighted avg       0.92      0.92      0.92     14000

💾 Model saved to       : models/sentiment_model.joblib
💾 Vectorizer saved to  : models/tfidf_vectorizer.joblib
```

### 🔮 Predicting Sentiment

```bash
python main.py predict --review "Absolutely wonderful! Best purchase I've ever made."
```

**Expected output:**

```
==================================================
  Sentiment Analysis Result
==================================================
  Review     : Absolutely wonderful! Best purchase I've ever made.
  Cleaned    : absolutely wonderful best purchase ever made
  Sentiment  : 😊  POSITIVE
  Confidence : 97.83%
==================================================
```

```bash
python main.py predict --review "Terrible product. Broke after one day. Total waste of money."
```

**Expected output:**

```
==================================================
  Sentiment Analysis Result
==================================================
  Review     : Terrible product. Broke after one day. Total waste of money.
  Cleaned    : terrible product broke one day total waste money
  Sentiment  : 😡  NEGATIVE
  Confidence : 95.41%
==================================================
```

---

## 📦 Dataset

This project uses the [**Amazon Fine Food Reviews**](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset from Kaggle.

| Property        | Details                                |
|-----------------|----------------------------------------|
| **Reviews**     | 568,454                                |
| **Columns**     | 10                                     |
| **Time Span**   | Oct 1999 – Oct 2012                    |
| **Score Range**  | 1 – 5 stars                            |
| **Key Columns** | `Text` (review body), `Score` (rating) |

**Label Binarisation:**

| Original Score | Mapped Label |
|:--------------:|:------------:|
| 1, 2           | Negative (0) |
| 3              | Neutral — *excluded by default* |
| 4, 5           | Positive (1) |

---

## 🤖 Model Details

### Algorithm

| Component             | Details                          |
|-----------------------|----------------------------------|
| **Feature Extraction** | TF-IDF (Term Frequency–Inverse Document Frequency) |
| **Classifier**         | Logistic Regression (liblinear) |
| **Task**               | Binary Sentiment Classification |

### Hyperparameters

| Parameter        | Value   | Description                              |
|------------------|---------|------------------------------------------|
| `MAX_FEATURES`   | 5,000   | Maximum vocabulary size for TF-IDF       |
| `MAX_ITER`       | 1,000   | Maximum iterations for logistic regression |
| `TEST_SIZE`      | 0.2     | Fraction of data reserved for testing    |
| `SAMPLE_SIZE`    | 21,000  | Number of reviews sampled for training   |
| `RANDOM_STATE`   | 42      | Seed for reproducibility                 |

---

## 🛠️ Tech Stack

| Technology       | Purpose                          |
|------------------|----------------------------------|
| **Python 3.8+**  | Core programming language        |
| **scikit-learn** | ML models & TF-IDF vectorisation |
| **pandas**       | Data manipulation & analysis     |
| **NumPy**        | Numerical computing              |
| **argparse**     | Command-line interface           |
| **logging**      | Application logging              |
| **joblib**       | Model serialisation              |

---

## 🔮 Future Improvements

| Improvement                  | Description                                                  |
|------------------------------|--------------------------------------------------------------|
| 🧠 **Deep Learning**        | Experiment with LSTM / BERT for improved accuracy            |
| 🌐 **REST API**             | Deploy as a Flask / FastAPI web service                      |
| 🖥️ **Web UI**               | Build an interactive Streamlit or Gradio dashboard           |
| 📊 **Multi-class**          | Extend to 5-class classification (1–5 stars)                 |
| 📈 **MLflow Integration**   | Track experiments, metrics, and model versions               |
| 🐳 **Docker**               | Containerise for portable deployment                         |
| ✅ **Unit Tests**            | Add pytest suite for all modules                             |
| ☁️ **Cloud Deployment**     | Deploy on AWS / GCP / Azure with CI/CD                       |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Kavishan Weerasinghe**

---

<p align="center">
  Made with ❤️ and Python
</p>
