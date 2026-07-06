# ============================================================
#   Iris Flower Classification using Machine Learning
#   Algorithm : K-Nearest Neighbors (KNN)
#   Author    : Senior Python AI Engineer
#   Python    : 3.12+
# ============================================================

# ─────────────────────────────────────────────────────────────
# SECTION 1 – Import Libraries
# ─────────────────────────────────────────────────────────────
import os                                        # for directory creation
import warnings                                  # suppress non-critical warnings
warnings.filterwarnings("ignore")

import numpy as np                               # numerical operations
import pandas as pd                              # data manipulation
import matplotlib.pyplot as plt                  # plotting
import seaborn as sns                            # statistical visualizations
import joblib                                    # saving / loading ML models

# Sklearn – dataset, preprocessing, model, metrics
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ─────────────────────────────────────────────────────────────
# SECTION 2 – Load Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("   Iris Flower Classification using KNN")
print("=" * 60)

# Load the built-in Iris dataset from sklearn
iris = load_iris()

# Convert to a pandas DataFrame for easier exploration
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Add the target column (0 = setosa, 1 = versicolor, 2 = virginica)
df["species"] = iris.target

# Map numeric target to human-readable flower names
df["species_name"] = df["species"].map(
    {0: "setosa", 1: "versicolor", 2: "virginica"}
)

# ─────────────────────────────────────────────────────────────
# SECTION 3 – Data Exploration
# ─────────────────────────────────────────────────────────────
print("\n── First 5 rows ──")
print(df.head())

print("\n── Dataset Info ──")
print(df.info())

print("\n── Shape (rows, columns) ──")
print(df.shape)

print("\n── Missing Values ──")
print(df.isnull().sum())

print("\n── Statistical Summary ──")
print(df.describe())

print("\n── Class Distribution ──")
print(df["species_name"].value_counts())

# ─────────────────────────────────────────────────────────────
# SECTION 4 – Visualization
# ─────────────────────────────────────────────────────────────

# Create images/ directory if it doesn't exist
os.makedirs("images", exist_ok=True)

# ── 4a. Pairplot ─────────────────────────────────────────────
print("\n[INFO] Generating pairplot …")
sns.pairplot(
    df.drop(columns=["species"]),   # drop numeric target; keep name column
    hue="species_name",
    palette="Set2",
    diag_kind="kde",
)
plt.suptitle("Iris Dataset – Pairplot", y=1.02, fontsize=14)
plt.savefig("images/pairplot.png", bbox_inches="tight", dpi=150)
plt.close()
print("[INFO] Saved → images/pairplot.png")

# ── 4b. Correlation Heatmap ──────────────────────────────────
print("[INFO] Generating heatmap …")
plt.figure(figsize=(8, 6))
# Compute correlation only on numeric feature columns
corr_matrix = df[iris.feature_names].corr()
sns.heatmap(
    corr_matrix,
    annot=True,          # show correlation values
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    square=True,
)
plt.title("Feature Correlation Heatmap", fontsize=14)
plt.tight_layout()
plt.savefig("images/heatmap.png", dpi=150)
plt.close()
print("[INFO] Saved → images/heatmap.png")

# ── 4c. Class Distribution Bar Chart ────────────────────────
print("[INFO] Generating class distribution chart …")
plt.figure(figsize=(7, 4))
ax = sns.countplot(
    data=df,
    x="species_name",
    palette="Set2",
    order=["setosa", "versicolor", "virginica"],
)
# Annotate each bar with its count
for p in ax.patches:
    ax.annotate(
        f"{int(p.get_height())}",
        (p.get_x() + p.get_width() / 2.0, p.get_height()),
        ha="center", va="bottom", fontsize=12,
    )
plt.title("Class Distribution", fontsize=14)
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("images/class_distribution.png", dpi=150)
plt.close()
print("[INFO] Saved → images/class_distribution.png")

# ─────────────────────────────────────────────────────────────
# SECTION 5 – Data Preprocessing
# ─────────────────────────────────────────────────────────────

# Separate features (X) and target (y)
X = df[iris.feature_names].values   # shape (150, 4)
y = df["species"].values             # shape (150,)

# Split into 80 % training and 20 % testing sets
# random_state ensures reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n[INFO] Training samples : {X_train.shape[0]}")
print(f"[INFO] Testing  samples : {X_test.shape[0]}")

# Normalize features using StandardScaler
# Fit on training data → transform both train and test
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# SECTION 6 – Model Training
# ─────────────────────────────────────────────────────────────

# Initialize KNN classifier with k = 5 neighbours
knn = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)

# Train (fit) the model on scaled training data
knn.fit(X_train_scaled, y_train)
print("\n[INFO] KNN model trained successfully.")

# ─────────────────────────────────────────────────────────────
# SECTION 7 – Prediction
# ─────────────────────────────────────────────────────────────

# Predict class labels for the test set
y_pred = knn.predict(X_test_scaled)

# Display predicted vs actual labels side-by-side
label_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
print("\n── Predicted vs Actual Labels ──")
print(f"{'Index':<8} {'Predicted':<15} {'Actual':<15}")
print("-" * 38)
for i, (pred, actual) in enumerate(zip(y_pred, y_test)):
    print(f"{i:<8} {label_map[pred]:<15} {label_map[actual]:<15}")

# ─────────────────────────────────────────────────────────────
# SECTION 8 – Evaluation
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   Model Evaluation Metrics")
print("=" * 60)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print(f"  Accuracy  : {accuracy  * 100:.2f} %")
print(f"  Precision : {precision * 100:.2f} %")
print(f"  Recall    : {recall    * 100:.2f} %")
print(f"  F1 Score  : {f1        * 100:.2f} %")

print("\n── Classification Report ──")
print(
    classification_report(
        y_test, y_pred,
        target_names=iris.target_names
    )
)

# ── Confusion Matrix heatmap ─────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
print("[INFO] Generating confusion matrix heatmap …")
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    linewidths=0.5,
)
plt.title("Confusion Matrix – KNN Classifier", fontsize=14)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=150)
plt.close()
print("[INFO] Saved → images/confusion_matrix.png")

# ─────────────────────────────────────────────────────────────
# SECTION 9 – Save the Trained Model
# ─────────────────────────────────────────────────────────────

# Save both the scaler and the model so new predictions are
# normalized consistently with the training data.
model_bundle = {"scaler": scaler, "model": knn}
joblib.dump(model_bundle, "iris_knn_model.pkl")
print("\n[INFO] Model saved → iris_knn_model.pkl")

# ─────────────────────────────────────────────────────────────
# SECTION 10 – Load Saved Model & Predict a New Flower
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("   Predicting a New Flower Sample")
print("=" * 60)

# Load the saved model bundle
loaded_bundle = joblib.load("iris_knn_model.pkl")
loaded_scaler = loaded_bundle["scaler"]
loaded_model  = loaded_bundle["model"]

# Sample input (given in the problem statement)
#   Sepal Length = 5.1, Sepal Width = 3.5
#   Petal Length = 1.4, Petal Width  = 0.2
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])

# Scale the new sample using the SAME scaler fitted on training data
new_flower_scaled = loaded_scaler.transform(new_flower)

# Predict the class label
predicted_class = loaded_model.predict(new_flower_scaled)[0]
predicted_name  = label_map[predicted_class]

# Also get probability scores for all three classes
probabilities = loaded_model.predict_proba(new_flower_scaled)[0]

print(f"\n  Input  : Sepal Length=5.1, Sepal Width=3.5, "
      f"Petal Length=1.4, Petal Width=0.2")
print(f"  Predicted Species : {predicted_name.upper()}  (class {predicted_class})")
print("\n  Class Probabilities:")
for name, prob in zip(iris.target_names, probabilities):
    print(f"    {name:<12} : {prob * 100:.1f} %")

print("\n" + "=" * 60)
print("   All done! Check the images/ folder for plots.")
print("=" * 60)
