import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print("Train/test rows:", len(X_train), "/", len(X_test))

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])

results = {}
for depth in (4, 8):
    tree = Pipeline([("prepare", preprocessing),
                     ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
    tree.fit(X_train, y_train)
    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]
    p = round(precision_score(y_test, predicted, zero_division=0), 3)
    r = round(recall_score(y_test, predicted, zero_division=0), 3)
    f1 = round(f1_score(y_test, predicted, zero_division=0), 3)
    auc = round(roc_auc_score(y_test, probability), 3)
    results[depth] = (f1, auc)
    print(f"\nDepth {depth}")
    print("Confusion matrix (rows = actual, cols = predicted; order no, yes):")
    print(confusion_matrix(y_test, predicted))
    print("Precision:", p)
    print("Recall:", r)
    print("F1-score:", f1)
    print("ROC-AUC:", auc)

print("\nComparison:")
print(f"{'depth':<8}| {'F1-score':<10}| ROC-AUC")
print("-" * 32)
for d, (f1, auc) in results.items():
    print(f"{d:<8}| {f1:<10.3f}| {auc:.3f}")

best = max(results, key=lambda d: results[d][0])
if results[4][0] == results[8][0]:
    print("\nBoth depths have the same test F1-score.")
else:
    print(f"\nDepth {best} has the better test F1-score ({results[best][0]:.3f}).")
