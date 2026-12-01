import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report, log_loss
from sklearn.calibration import CalibratedClassifierCV

SMOKE = False 
FOLDS = 3 if SMOKE else 5
N_ITER = 3 if SMOKE else 12

df = pd.read_csv("cicids2017_downsampled.csv")
if SMOKE:
    df = df.groupby('Label').head(5000)   # about 60K rows, keeps all rare rows
X = df.drop(columns=['Label'])
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

BASE = dict(n_estimators=100, max_depth=20, class_weight='balanced',
            random_state=42, n_jobs=-1)
skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=42)

print("\n=== 1. Baseline CV (all features) ===")
scores = cross_val_score(RandomForestClassifier(**BASE), X_train, y_train,
                         cv=skf, scoring='f1_macro')
print(f"Macro F1: {scores.mean():.4f} +/- {scores.std():.4f}")

print("\n=== 2. Ablation: without Destination Port ===")
X_train_noport = X_train.drop(columns=['Destination Port'])
scores2 = cross_val_score(RandomForestClassifier(**BASE), X_train_noport, y_train,
                          cv=skf, scoring='f1_macro')
print(f"Macro F1: {scores2.mean():.4f} +/- {scores2.std():.4f}")

print("\n=== 3. Feature importance and top-k ===")
rf = RandomForestClassifier(**BASE).fit(X_train, y_train)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(20))
for k in [10, 20, 40]:
    top = imp.index[:k]
    s = cross_val_score(RandomForestClassifier(**BASE), X_train[top], y_train,
                        cv=skf, scoring='f1_macro')
    print(f"Top {k} features: {s.mean():.4f}")

print("\n=== 4. Hyperparameter search ===")
train_df = X_train.assign(Label=y_train).sample(frac=1, random_state=42)
small = train_df.groupby('Label').head(20000)
Xs, ys = small.drop(columns=['Label']), small['Label']

param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'min_samples_leaf': [1, 2, 5],
    'max_features': ['sqrt', 'log2', 0.3],
}
search = RandomizedSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
    param_dist, n_iter=N_ITER, cv=3, scoring='f1_macro', random_state=42)
search.fit(Xs, ys)
print("Best params:", search.best_params_)
print("Search score (subset only, do not quote):", search.best_score_)

best_rf = RandomForestClassifier(class_weight='balanced', random_state=42,
                                 n_jobs=-1, **search.best_params_)
best_rf.fit(X_train, y_train)

print("\n=== 5. Calibration ===")
cal = CalibratedClassifierCV(
    RandomForestClassifier(class_weight='balanced', random_state=42,
                           n_jobs=-1, **search.best_params_),
    method='sigmoid', cv=3)
cal.fit(X_train, y_train)
print("Log loss before:", log_loss(y_test, best_rf.predict_proba(X_test), labels=best_rf.classes_))
print("Log loss after: ", log_loss(y_test, cal.predict_proba(X_test), labels=cal.classes_))

print("\n=== 6. Test set: baseline vs tuned (unweighted) ===")
base_model = joblib.load("nids_model.pkl")
for name, m in [("baseline", base_model), ("tuned", best_rf)]:
    p = m.predict(X_test)
    print(f"{name}: accuracy={accuracy_score(y_test, p):.4f}, macro F1={f1_score(y_test, p, average='macro'):.4f}")

print("\n=== 7. Tuned model, unweighted report ===")
print(classification_report(y_test, best_rf.predict(X_test), zero_division=0))

print("\n=== 8. Tuned model, realistic benign ratio (weighted) ===")
KEEP_FRACTION = 200000 / 2146899
w = np.where(y_test == 'BENIGN', 1 / KEEP_FRACTION, 1.0)
print(classification_report(y_test, best_rf.predict(X_test), sample_weight=w, zero_division=0))

joblib.dump(best_rf, "nids_model_v2.pkl")
joblib.dump(cal, "nids_model_v2_calibrated.pkl")
print("\nSaved nids_model_v2.pkl and nids_model_v2_calibrated.pkl")