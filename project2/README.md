# 🌸 Iris Flower Classification using Machine Learning

A complete beginner-friendly Machine Learning project that classifies Iris flowers into three species using the **K-Nearest Neighbors (KNN)** algorithm.

---

## 📌 Project Overview

The Iris dataset is one of the most well-known datasets in machine learning. This project walks through the full ML pipeline:

- Loading and exploring the dataset
- Visualizing patterns and correlations
- Preprocessing data (scaling)
- Training a KNN classifier
- Evaluating model performance
- Saving & loading the trained model
- Predicting new flower species from custom input

---

## 🌼 Dataset

| Property       | Details                          |
|----------------|----------------------------------|
| Source         | `sklearn.datasets.load_iris()`   |
| Samples        | 150                              |
| Features       | 4 (sepal/petal length & width)   |
| Classes        | 3 (setosa, versicolor, virginica)|
| Missing Values | None                             |

**Features:**
- `sepal length (cm)`
- `sepal width (cm)`
- `petal length (cm)`
- `petal width (cm)`

---

## 📚 Libraries Used

| Library        | Purpose                              |
|----------------|--------------------------------------|
| `numpy`        | Numerical operations                 |
| `pandas`       | Data loading and manipulation        |
| `matplotlib`   | Base plotting library                |
| `seaborn`      | Statistical visualizations           |
| `scikit-learn` | ML model, metrics, preprocessing     |
| `joblib`       | Saving and loading the trained model |

---

## ⚙️ Installation

### 1. Clone / Download the project

```
Iris_Classification/
├── main.py
├── requirements.txt
├── README.md
├── iris_knn_model.pkl       ← generated on first run
└── images/                  ← generated on first run
    ├── pairplot.png
    ├── heatmap.png
    ├── class_distribution.png
    └── confusion_matrix.png
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Execution Steps

```bash
# Make sure you are inside the Iris_Classification/ folder
cd Iris_Classification

# Run the project
python main.py
```

---

## 📊 Output

### Console output includes:
- First 5 rows of the dataset
- Dataset shape, info, missing values
- Statistical summary
- Predicted vs Actual label table
- Accuracy, Precision, Recall, F1 Score
- Full Classification Report
- New flower prediction with class probabilities

### Generated files:
| File                         | Description                          |
|------------------------------|--------------------------------------|
| `iris_knn_model.pkl`         | Saved KNN model + scaler bundle      |
| `images/pairplot.png`        | Pairwise feature scatter plots       |
| `images/heatmap.png`         | Feature correlation heatmap          |
| `images/class_distribution.png` | Bar chart of class counts         |
| `images/confusion_matrix.png`| Confusion matrix heatmap             |

### Expected accuracy: **~97 %**

---

## 🔮 Sample Prediction

Input used in the project:

```
Sepal Length = 5.1
Sepal Width  = 3.5
Petal Length = 1.4
Petal Width  = 0.2
```

**Predicted Species → SETOSA**

---

## 🚀 Future Improvements

1. **Try other classifiers** – SVM, Random Forest, Logistic Regression, Decision Tree and compare accuracy.
2. **Hyperparameter tuning** – Use `GridSearchCV` to find the optimal value of `k`.
3. **Cross-validation** – Apply k-fold cross-validation for more robust evaluation.
4. **Web app** – Wrap the model in a Flask or Streamlit web interface.
5. **Feature importance** – Use tree-based models to visualize which features matter most.
6. **Larger datasets** – Extend the pipeline to real-world flower image classification using CNNs.

---

## 👨‍💻 Author

Built as a complete beginner-friendly ML project template.  
Feel free to fork, extend, and experiment!
