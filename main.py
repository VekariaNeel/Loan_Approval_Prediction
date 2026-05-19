import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
import warnings
warnings.filterwarnings('ignore')

# ── Load & clean ──────────────────────────────────────────────────────────────
df = pd.read_csv('loan_approval_dataset.csv')
df.columns = df.columns.str.strip()
df = df.drop(columns=['loan_id'])

# ── Encode categoricals ───────────────────────────────────────────────────────
le = LabelEncoder()
df['education']    = le.fit_transform(df['education'].str.strip())      # Graduate=0
df['self_employed']= le.fit_transform(df['self_employed'].str.strip())  # No=0
df['loan_status']  = (df['loan_status'].str.strip() == 'Approved').astype(int)

X = df.drop(columns=['loan_status'])
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Train 3 models ────────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    Xtr = X_train_s if name == 'Logistic Regression' else X_train
    Xte = X_test_s  if name == 'Logistic Regression' else X_test
    model.fit(Xtr, y_train)
    y_pred  = model.predict(Xte)
    y_prob  = model.predict_proba(Xte)[:,1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_prob)
    cv      = cross_val_score(model,
                              X_train_s if name=='Logistic Regression' else X_train,
                              y_train, cv=5, scoring='accuracy').mean()
    results[name] = dict(model=model, y_pred=y_pred, y_prob=y_prob,
                         acc=acc, auc=auc, cv=cv)
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"  Accuracy: {acc:.4f}  |  AUC: {auc:.4f}  |  CV-Acc: {cv:.4f}")
    print(classification_report(y_test, y_pred,
                                 target_names=['Rejected','Approved']))

# ── Figure 1 – Confusion matrices ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Rejected','Approved'],
                yticklabels=['Rejected','Approved'])
    ax.set_title(f"{name}\nAcc={r['acc']:.3f}", fontsize=10)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Figure 2 – ROC curves ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
colors = ['#2196F3','#4CAF50','#FF5722']
for (name, r), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})", color=color, lw=2)
ax.plot([0,1],[0,1],'--', color='gray', alpha=0.5)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves – All Models', fontweight='bold')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Figure 3 – Feature importance (best model = RF or GB) ─────────────────────
best_name = max(results, key=lambda k: results[k]['auc'])
best_model = results[best_name]['model']
feat_imp = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
colors_bar = ['#EF5350' if v > feat_imp.median() else '#42A5F5' for v in feat_imp]
feat_imp.plot(kind='barh', ax=ax, color=colors_bar)
ax.set_title(f'Feature Importance – {best_name}', fontweight='bold')
ax.set_xlabel('Importance Score')
ax.axvline(feat_imp.median(), color='gray', linestyle='--', alpha=0.5, label='Median')
ax.legend()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# ── Figure 4 – Model comparison bar chart ─────────────────────────────────────
summary = pd.DataFrame({
    'Accuracy': [r['acc'] for r in results.values()],
    'AUC':      [r['auc'] for r in results.values()],
    'CV Acc':   [r['cv']  for r in results.values()],
}, index=results.keys())

fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(len(summary))
w = 0.25
bars = [('#2196F3','Accuracy'), ('#4CAF50','AUC'), ('#FF9800','CV Acc')]
for i, (color, col) in enumerate(bars):
    ax.bar(x + i*w, summary[col], w, label=col, color=color, alpha=0.85)
ax.set_xticks(x + w); ax.set_xticklabels(summary.index, fontsize=10)
ax.set_ylim(0.85, 1.0); ax.set_ylabel('Score')
ax.set_title('Model Comparison', fontweight='bold')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\n✅ Best model: {best_name}  (AUC = {results[best_name]['auc']:.4f})")
print("✅ All charts saved.")
