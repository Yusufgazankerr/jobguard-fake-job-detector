# JobGuard – Fake Job Posting Detection System

JobGuard is an end-to-end machine learning project that detects **fraudulent job postings** using natural language processing (NLP) and classical machine learning models.  
The project is designed to be **portfolio-ready**, **interview-friendly**, and **GitHub-safe**, with clean modular code, reproducible experiments, and command-line interfaces for both training and inference.

---

## 🚀 Project Overview

Online job platforms are increasingly targeted by scammers posting fake job advertisements.  
The goal of JobGuard is to **automatically identify fraudulent job postings** based on their textual content and structural patterns.

This project:
- Analyzes real-world job posting data
- Explores linguistic and missing-data patterns in fraudulent posts
- Trains and compares multiple ML models
- Provides CLI tools for training and prediction

---

## 📊 Dataset

- Source: Public Kaggle dataset of real and fake job postings
- Size: **17,880 job postings**
- Features:
  - Text fields: title, description, company profile, requirements, benefits
  - Binary indicators: telecommuting, has_company_logo, has_questions
- Target:
  - `fraudulent`  
    - `0` → real job posting  
    - `1` → fraudulent job posting

⚠️ **Note:**  
The dataset is **not included in this repository** to keep the project GitHub-safe.  
Users must download it separately and place it in `data/raw/`.

---

## 🔍 Exploratory Data Analysis (EDA)

Key findings from EDA:

- Strong **class imbalance**:
  - ~95% real postings
  - ~5% fraudulent postings
- Fraudulent postings often:
  - Have **many missing fields**
  - Contain **shorter, more generic text**
  - Use repeated scam-like phrases (e.g. *“work from home”*, *“no experience needed”*)
- Missingness itself turned out to be a strong signal for fraud

EDA is documented in: notebooks/01_eda.ipynb

---

## 🧠 Modeling Approach

### Text Representation

- Combined multiple text fields into a single input:
  - title
  - company_profile
  - description
  - requirements
  - benefits
- Converted text to numeric features using **TF-IDF**
  - Unigrams + bigrams
  - Vocabulary capped for efficiency

---

### Models Compared

Three linear text classifiers were trained and evaluated:

| Model                | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) |
|---------------------|------------------|---------------|------------|
| Logistic Regression | 0.78             | **0.92**      | 0.84       |
| Linear SVM          | **0.94**         | 0.87          | **0.91**   |
| SGDClassifier       | 0.86             | 0.90          | 0.88       |

**Interpretation:**
- **Logistic Regression** → recall-heavy (catches most fraud)
- **Linear SVM** → precision-heavy (fewer false positives)
- **SGDClassifier** → best balance between precision and recall

➡️ **SGDClassifier** was selected as the **default production model**.

**Model comparison experiments are available in:**
notebooks/02_model_baseline.ipynb
notebooks/03_model_comparison.ipynb

---

## 🏗 Project Structure
* jobguard-fake-job-detector/
* ├─ data/
* │ ├─ raw/ # dataset (ignored by git)
* │ └─ processed/
* ├─ notebooks/
* │ ├─ 01_eda.ipynb
* │ ├─ 02_model_baseline.ipynb
* │ └─ 03_model_comparison.ipynb
* ├─ src/
* │ └─ jobguard/
* │ ├─ config.py
* │ ├─ data_loading.py
* │ ├─ preprocessing.py
* │ ├─ models.py
* │ ├─ train_pipeline.py
* │ └─ inference.py
* ├─ scripts/
* │ ├─ train_model.py
* │ └─ predict_cli.py
* ├─ models/ # trained models (git-ignored)
* ├─ requirements.txt
* └─ README.md


---

## ⚙️ Installation

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

Place the dataset file in:
data/raw/fake_job_postings.csv

---

## Training a Model

Train the default (balanced) model:

python scripts/train_model.py


Train a specific model:

python scripts/train_model.py --model sgd
python scripts/train_model.py --model logreg
python scripts/train_model.py --model linear_svm


Trained models are saved to:
models/<model_name>_model.joblib

 --- 

## 🔮 Predicting a Job Posting (CLI)
Windows (PowerShell)
python scripts/predict_cli.py --model sgd --title "Work from home data entry job" --description "No experience needed. Get paid weekly."

Linux / macOS
python scripts/predict_cli.py \
  --model sgd \
  --title "Work from home data entry job" \
  --description "No experience needed. Get paid weekly."

--- 

## Example Output
**Predicted label:** FRAUDULENT (class 1)
**Confidence (probability of fraud):** 0.9955

---

## 📷 Example Prediction Screenshots

### Fraudulent job detected (CLI)

![Fraudulent job example](docs/images/prediction_fraud_cli.png)

### Real job detected (CLI)

![Real job example](docs/images/prediction_real_cli.png)

---

## 🧩 Design Choices

* Classical ML over deep learning
  * Faster training
  * Easier interpretability
  * More suitable for sparse TF-IDF features
* Multiple models retained
  * Recall-heavy, precision-heavy, and balanced options
* Modular codebase
  * Clean separation of training, inference, and experimentation

---

## 📌 Future Improvements
* Explicit missing-value indicator features
* Hyperparameter tuning with cross-validation
* REST API or web interface
* Model calibration and threshold tuning
* Model monitoring and drift detection

---

## 👤 Author
**Yusuf Gazanker**

**BSc Software Engineering**

**Interests: Machine Learning, Data Engineering, Backend Systems**

---

## 📜 License
This project is for educational and portfolio purposes.