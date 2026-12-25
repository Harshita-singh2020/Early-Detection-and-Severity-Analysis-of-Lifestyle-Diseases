"""Train the stacked ensemble and export it to docs/model.json for the website."""
import json, os, urllib.request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
PATH = "data/processed.cleveland.data"
COLS = "age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal target".split()

def load():
    if not os.path.exists(PATH):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL, PATH)
    df = pd.read_csv(PATH, names=COLS, na_values="?").dropna()
    return df[COLS[:-1]], (df["target"] > 0).astype(int)

def models():
    base = [("Logistic Regression", LogisticRegression(max_iter=1000)),
            ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42))]
    stack = StackingClassifier(base, final_estimator=LogisticRegression(), cv=5)
    # Scaling sits inside the pipeline, so it is fitted on training data only.
    return {n: Pipeline([("scale", StandardScaler()), ("model", m)])
            for n, m in base + [("Stacked Ensemble", stack)]}

def tree(t):
    t = t.tree_
    v = t.value[:, 0, :]
    return {"l": t.children_left.tolist(), "r": t.children_right.tolist(),
            "f": t.feature.tolist(), "t": t.threshold.tolist(),
            "p": (v[:, 1] / v.sum(axis=1)).tolist()}

def linear(m):
    return {"w": m.coef_[0].tolist(), "b": float(m.intercept_[0])}

def main():
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(10, shuffle=True, random_state=42)
    results, ms = [], models()
    for name, m in ms.items():
        acc = accuracy_score(yte, m.fit(Xtr, ytr).predict(Xte))
        s = cross_val_score(m, X, y, cv=cv)
        results.append({"name": name, "test": acc, "cv": s.mean(), "std": s.std()})
        print(f"{name:20s} test={acc:.3f}  10-fold={s.mean():.3f} +/- {s.std():.3f}")
    final = ms["Stacked Ensemble"]
    pred = final.predict(Xte)
    print(classification_report(yte, pred))
    sc, st = final["scale"], final["model"]
    lr, dt, rf = st.estimators_
    out = {"features": COLS[:-1], "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
           "lr": linear(lr), "dt": tree(dt), "rf": [tree(e) for e in rf.estimators_],
           "meta": linear(st.final_estimator_), "results": results,
           "cm": confusion_matrix(yte, pred).tolist()}
    os.makedirs("docs", exist_ok=True)
    with open("docs/model.json", "w") as f:
        json.dump(out, f)
    print("Saved docs/model.json")

if __name__ == "__main__":
    main()
