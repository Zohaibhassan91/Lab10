import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 60 / 20 / 20: hold out 20% test, then 25% of the remaining 80% = 20% validation
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest)
print("Train/validation/test rows:", len(X_train), "/", len(X_val), "/", len(X_test))

def make_pipeline(model):
    preprocessing = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prepare", preprocessing), ("model", model)])

candidates = []
for k in (3, 5, 9):
    candidates.append((f"KNN (n_neighbors={k})", KNeighborsClassifier(n_neighbors=k)))
for d in (3, 5, 8):
    candidates.append((f"Decision Tree (max_depth={d})", DecisionTreeClassifier(max_depth=d, random_state=42)))

print("\nValidation F1-scores:")
scores = []
for name, model in candidates:
    pipe = make_pipeline(model).fit(X_train, y_train)
    f1 = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    scores.append(f1)
    print(f"  {name:<30} F1 = {f1:.3f}")

best = max(range(len(scores)), key=lambda i: scores[i])
best_name, best_model = candidates[best]
print(f"\nChosen classifier and setting: {best_name} (validation F1 = {scores[best]:.3f})")

final = make_pipeline(best_model).fit(X_train, y_train)
predicted = final.predict(X_test)
probability = final.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
rec = recall_score(y_test, predicted, zero_division=0)
print("\nFinal test results (untouched test set):")
print("Confusion matrix (rows = actual, cols = predicted; order no, yes):")
print(cm)
print("Precision:", round(precision_score(y_test, predicted, zero_division=0), 3))
print("Recall:", round(rec, 3))
print("F1-score:", round(f1_score(y_test, predicted, zero_division=0), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, probability), 3))

fn, tp = cm[1, 0], cm[1, 1]
print("\nConclusion:")
print(f"The chosen model missed {fn} of {fn + tp} actual subscribers (false negatives), "
      f"giving a recall of only {rec:.3f}. Because the 'yes' class is rare, the model favours 'no', "
      "so many interested clients would never be contacted. For a bank, lowering false negatives "
      "(raising recall) matters, even at the cost of extra false positives.")
