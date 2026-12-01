import pandas as pd, numpy as np, joblib, shap
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

print("Loading model and data...")
model = joblib.load("nids_model_xgboost.pkl")
le = joblib.load("label_encoder.pkl")
df = pd.read_csv("cicids2017_downsampled.csv")

X = df.drop(columns=['Label'])
y_enc = le.transform(df['Label'])
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

labels = list(le.classes_)
y_pred = model.predict(X_test)

# ---- 1. Confusion matrices ----
cm = confusion_matrix(y_test, y_pred, labels=range(len(labels)))

def draw(matrix, title, fname, fmt='d', norm=None, vmax=None):
    plt.figure(figsize=(14, 12))
    sns.heatmap(matrix, annot=True, fmt=fmt, cmap='Blues', norm=norm, vmax=vmax,
                xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title(title)
    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()
    print("Saved", fname)

draw(cm, 'NIDS Confusion Matrix (XGBoost) - 15 Classes', 'confusion_matrix_xgb.png')
draw(cm, 'NIDS Confusion Matrix (XGBoost) - Log Scale', 'confusion_matrix_log_xgb.png',
     norm=LogNorm())
cm_norm = confusion_matrix(y_test, y_pred, labels=range(len(labels)), normalize='true')
draw(cm_norm, 'NIDS Confusion Matrix (XGBoost) - Row-normalized (= recall)',
     'confusion_matrix_norm_xgb.png', fmt='.2f', vmax=1.0)

# ---- 2. SHAP (stratified sample: up to 50 rows per class) ----
print("\nComputing SHAP values...")
test_df = X_test.copy()
test_df['_y'] = y_test
sample = test_df.groupby('_y').head(50).drop(columns=['_y'])

explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(sample)
if isinstance(sv, np.ndarray) and sv.ndim == 3:
    sv = [sv[:, :, i] for i in range(sv.shape[2])]

plt.figure()
shap.summary_plot(sv, sample, plot_type="bar", class_names=labels,
                  show=False, max_display=15)
plt.tight_layout()
plt.savefig('shap_summary_xgb.png', dpi=150)
plt.close()
print("Saved shap_summary_xgb.png")

# ---- 3. Explain one PortScan prediction ----
pi = labels.index('PortScan')
example = X_test[y_test == pi].iloc[[0]]
pred_idx = int(model.predict(example)[0])
print("\nPrediction:", labels[pred_idx])

ex = explainer.shap_values(example)
vals = ex[pred_idx][0] if isinstance(ex, list) else ex[0, :, pred_idx]
print(pd.Series(vals, index=X.columns).sort_values(key=abs, ascending=False).head(10))
print("\nDone.")