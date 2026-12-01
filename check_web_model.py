import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

# Same loading and same split as train_web_attack_model.py
df = pd.read_csv("payload_full.csv")
df = df.dropna(subset=["payload"])
df["payload"] = df["payload"].astype(str)

X = df["payload"]
y = df["attack_type"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- CHECK 1: do train and test share identical payloads? ----
print("=== CHECK 1: duplicate payloads ===")
print(f"Total rows: {len(df)}, unique payloads: {df['payload'].nunique()}")
overlap = set(X_train) & set(X_test)
print(f"Unique test payloads: {len(set(X_test))}")
print(f"Of those, also present in train: {len(overlap)}")
test_rows_leaked = X_test.isin(set(X_train)).sum()
print(f"Test ROWS whose payload also appears in train: {test_rows_leaked} of {len(X_test)} "
      f"({test_rows_leaked / len(X_test):.1%})")

# ---- CHECK 2: which character patterns drive each class? ----
print("\n=== CHECK 2: top n-grams per class ===")
model = joblib.load("web_attack_model.pkl")
vectorizer = joblib.load("web_attack_vectorizer.pkl")
names = np.array(vectorizer.get_feature_names_out())
for i, cls in enumerate(model.classes_):
    top = names[np.argsort(model.coef_[i])[-8:][::-1]]
    print(f"{cls} -> {[repr(t) for t in top]}")


print("\n=== CHECK 3: robustness ===")
from urllib.parse import quote
tests = {
    "plain sqli": "' OR '1'='1",
    "url-encoded sqli": quote("' OR '1'='1"),
    "uppercase sqli": "' OR 1=1 --",
    "xss with 'xss'": "<script>alert('xss')</script>",
    "xss without 'xss'": "<img src=x onerror=alert(document.cookie)>",
    "benign with symbols": "name=O'Brien&city=St. John's",
    "benign json-like": '{"user": "bob", "page": 2}',
}
vec = vectorizer.transform(list(tests.values()))
for (k, v), p, pr in zip(tests.items(), model.predict(vec), model.predict_proba(vec).max(axis=1)):
    print(f"{k:22s} -> {p} ({pr:.2f})")