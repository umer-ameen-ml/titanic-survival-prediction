# 🚢 Titanic Survival Prediction

A machine learning project that predicts passenger survival on the Titanic using a **Decision Tree Classifier** with **SMOTE** oversampling, **GridSearchCV** hyperparameter tuning, and professional dark-theme visualizations.

---

## 📌 Project Overview

The Titanic dataset is a classic binary classification problem. This project predicts whether a passenger survived or not based on features like age, gender, class, and more.

**Key techniques used:**
- Data preprocessing & missing value handling
- SMOTE to handle class imbalance
- Decision Tree Classifier
- GridSearchCV for best hyperparameter selection
- Feature Importance analysis
- Professional dark-theme graphs (PNG)

---

## 📁 Project Structure

```
titanic-survival-prediction/
│
├── titanic_survival_prediction.ipynb   # Jupyter Notebook (main)
├── titanic_survival.py                 # Python script
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Files to exclude from git
├── README.md                           # Project documentation
│
└── outputs/                            # Generated after running
    ├── smote_distribution.png
    ├── confusion_matrix.png
    └── feature_importance.png
```

---

## 📊 Dataset

This project uses the Titanic Dataset — a real-world passenger manifest from the 1912 Titanic disaster.

- **891** passengers in training set
- **Features:** Age, Sex, Pclass, Fare, Embarked, Cabin, etc.
- **Target:** Survived (0 = Dead, 1 = Survived)

> ⚠️ Dataset not included. Download `train.csv` and update the path in the script.

---

## ⚙️ How It Works

1. **Load Data** — Read CSV and inspect survival distribution
2. **Preprocessing** — Fill missing values (Age, Cabin, Embarked)
3. **Encoding** — One-hot encode categorical features
4. **Train/Test Split** — 80/20 split
5. **SMOTE** — Balance classes in training data
6. **Baseline Model** — Decision Tree with `max_depth=3`
7. **GridSearchCV** — Find best `criterion` and `max_depth`
8. **Best Model** — Predict using optimized parameters
9. **Feature Importance** — Rank features by importance
10. **Graphs** — 3 professional dark-theme visualizations saved as PNG

---

## 📈 Results

| Model | Accuracy |
|-------|----------|
| Baseline Decision Tree | ~80% |
| Best Model (GridSearchCV) | Improved |

---

## 📊 Visualizations

| Graph | Description |
|-------|-------------|
| `smote_distribution.png` | Class distribution before vs after SMOTE |
| `confusion_matrix.png` | Confusion matrix of best model |
| `feature_importance.png` | Top 10 features ranked by importance |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/umer-ameen-ml/titanic-survival-prediction.git
cd titanic-survival-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Download `train.csv` and update the path in the script:

```python
df = pd.read_csv(r"path\to\your\train.csv")
```

### 4. Run the Notebook

Open `titanic_survival_prediction.ipynb` in Jupyter and run all cells.

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading and preprocessing |
| `scikit-learn` | Model training, GridSearchCV, evaluation |
| `imbalanced-learn` | SMOTE oversampling |
| `matplotlib` | Professional dark-theme visualizations |

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙋‍♂️ Author

**Umer Ameen**
