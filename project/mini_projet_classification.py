"""
=======================================================================
Mini Projet : Détection de Stress Environnemental des Plantes
         via Apprentissage Automatique sur Signaux Électrophysiologiques
=======================================================================
Dataset   : PhytoNodes
Classes   : NoStimulus | Temp | Wind
Pipeline  : Chargement → Features → ML → Évaluation → Visualisation
=======================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
import os
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['figure.facecolor'] = 'white'
sns.set_style("whitegrid")

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_PATH         = "dataset"
N_FILES_PER_CLASS = 30      # nombre de fichiers chargés par classe
SAMPLING_RATE     = 0.578   # Hz  (~1 mesure / 1.73 s)
COLORS = {
    'NoStimulus': '#2196F3',
    'Temp':       '#F44336',
    'Wind':       '#4CAF50',
}
CLASSES = {
    'NoStimulus': os.path.join(BASE_PATH, 'NoStimulus'),
    'Temp':       os.path.join(BASE_PATH, 'Temp'),
    'Wind':       os.path.join(BASE_PATH, 'Wind'),
}

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 1 — Chargement des données
# ══════════════════════════════════════════════════════════════════════════════
def load_class_files(folder, label, n=N_FILES_PER_CLASS):
    files = sorted([f for f in os.listdir(folder) if f.endswith('.csv')])[:n]
    records = []
    for fname in files:
        try:
            df = pd.read_csv(os.path.join(folder, fname))
            if 'differential_potential_CH1' in df.columns:
                records.append((df, label, fname))
        except Exception:
            pass
    return records


print("=" * 65)
print("  MINI PROJET - Detection de Stress Environnemental des Plantes")
print("=" * 65)
print("\n[1/5] Chargement des données...")

all_records = []
for label, folder in CLASSES.items():
    records = load_class_files(folder, label)
    all_records.extend(records)
    print(f"      {label:<15}: {len(records)} fichiers")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 2 — Extraction de features
# ══════════════════════════════════════════════════════════════════════════════
def extract_features(df):
    """Extrait 16 features (8 par canal) depuis un enregistrement."""
    feats = {}
    for ch in ['differential_potential_CH1', 'differential_potential_CH2']:
        s   = df[ch].dropna().values.astype(float)
        s_c = s - np.mean(s)   # signal centré (sans composante DC)
        tag = ch[-3:]           # → 'CH1' ou 'CH2'

        # — Domaine temporel —
        feats[f'{tag}_std']      = np.std(s)
        feats[f'{tag}_range']    = np.max(s) - np.min(s)
        feats[f'{tag}_skew']     = skew(s_c)
        feats[f'{tag}_kurtosis'] = kurtosis(s_c)
        feats[f'{tag}_energy']   = np.mean(s_c ** 2)

        # — Domaine fréquentiel (Welch PSD) —
        freqs, psd = sp_signal.welch(
            s_c, fs=SAMPLING_RATE, nperseg=min(256, len(s_c) // 4)
        )
        feats[f'{tag}_dom_freq']       = freqs[np.argmax(psd)]
        feats[f'{tag}_spectral_power'] = np.sum(psd)
        low  = np.sum(psd[freqs < 0.05])
        high = np.sum(psd[freqs >= 0.05]) + 1e-10
        feats[f'{tag}_lf_hf_ratio']   = low / high

    return feats


print("\n[2/5] Extraction des features...")
X_list, y_list = [], []
feature_names = None

for df, label, _ in all_records:
    feats = extract_features(df)
    if feature_names is None:
        feature_names = list(feats.keys())
    X_list.append(list(feats.values()))
    y_list.append(label)

X = np.array(X_list)
y = np.array(y_list)
print(f"      Dataset : {X.shape[0]} échantillons × {X.shape[1]} features")

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 3 — Visualisation des signaux
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/5] Génération des figures...")

# Figure 1 — Signaux bruts par classe
fig, axes = plt.subplots(3, 1, figsize=(14, 9))
fig.suptitle(
    "Figure 1 — Signaux Électrophysiologiques par Condition (CH1, 1000 premiers points)",
    fontsize=12, fontweight='bold'
)
for idx, label in enumerate(CLASSES.keys()):
    sample_df = next(r[0] for r in all_records if r[1] == label)
    ch1 = sample_df['differential_potential_CH1'].values[:1000]
    t   = np.arange(len(ch1)) / (SAMPLING_RATE * 60)  # minutes

    axes[idx].plot(t, ch1, color=COLORS[label], linewidth=0.9)
    axes[idx].set_title(f"Condition : {label}", fontweight='bold', color=COLORS[label])
    axes[idx].set_ylabel("Potentiel (u.b.)")
    axes[idx].grid(True, alpha=0.3)

axes[2].set_xlabel("Temps (minutes)")
plt.tight_layout()
plt.savefig("fig1_signaux.png", dpi=150, bbox_inches='tight')
plt.show()

# Figure 2 — Distribution des 4 features les plus discriminantes
df_feat = pd.DataFrame(X, columns=feature_names)
df_feat['label'] = y

key_feats = ['CH1_std', 'CH1_energy', 'CH1_dom_freq', 'CH1_lf_hf_ratio']
# vérification que les clés existent
key_feats = [f for f in key_feats if f in df_feat.columns]
labels_fr  = ['Écart-type CH1', 'Énergie CH1',
               'Fréquence dominante CH1', 'Ratio BF/HF CH1']

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Figure 2 — Distribution des Features Clés par Classe",
             fontsize=12, fontweight='bold')

for ax, feat, title in zip(axes.flatten(), key_feats, labels_fr):
    for label, color in COLORS.items():
        vals = df_feat[df_feat['label'] == label][feat]
        ax.hist(vals, bins=15, alpha=0.65, label=label,
                color=color, edgecolor='white')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Valeur")
    ax.set_ylabel("Fréquence")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig2_features.png", dpi=150, bbox_inches='tight')
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 4 — Entraînement et évaluation des modèles
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/5] Entraînement des modèles ML...")

scaler  = StandardScaler()
X_sc    = scaler.fit_transform(X)
X_tr, X_te, y_tr, y_te = train_test_split(
    X_sc, y, test_size=0.25, random_state=42, stratify=y
)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)':     SVC(kernel='rbf', C=10, gamma='scale', random_state=42),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    model.fit(X_tr, y_tr)
    y_pred    = model.predict(X_te)
    cv_scores = cross_val_score(model, X_sc, y, cv=cv, scoring='f1_weighted')
    report    = classification_report(y_te, y_pred, output_dict=True)
    results[name] = {
        'model': model, 'y_pred': y_pred,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'report': report,
    }
    print(f"\n  -- {name}")
    print(f"     Accuracy  (test) : {report['accuracy']:.3f}")
    print(f"     F1-score  (CV-5) : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
    print(classification_report(y_te, y_pred))

# ══════════════════════════════════════════════════════════════════════════════
# ÉTAPE 5 — Figures de résultats
# ══════════════════════════════════════════════════════════════════════════════
print("[5/5] Figures de résultats...")

# Figure 3 — Matrices de confusion
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Figure 3 — Matrices de Confusion", fontsize=12, fontweight='bold')

class_names = list(CLASSES.keys())
for ax, (name, res) in zip(axes, results.items()):
    cm   = confusion_matrix(y_te, res['y_pred'], labels=class_names)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    acc = res['report']['accuracy']
    ax.set_title(f"{name}\nAccuracy = {acc:.3f}", fontweight='bold')

plt.tight_layout()
plt.savefig("fig3_confusion.png", dpi=150, bbox_inches='tight')
plt.show()

# Figure 4 — Importance des features (Random Forest)
rf          = results['Random Forest']['model']
importances = pd.Series(rf.feature_importances_, index=feature_names)
top10       = importances.nlargest(10).sort_values()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(top10.index, top10.values, color='steelblue', edgecolor='white')
ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=9)
ax.set_title("Figure 4 — Top 10 Features les Plus Importantes (Random Forest)",
             fontweight='bold')
ax.set_xlabel("Importance (Gini)")
ax.set_xlim(0, top10.values.max() * 1.2)
plt.tight_layout()
plt.savefig("fig4_importance.png", dpi=150, bbox_inches='tight')
plt.show()

# Figure 5 — Comparaison des modèles (barplot accuracy + F1)
fig, ax = plt.subplots(figsize=(8, 5))
model_names = list(results.keys())
accuracies  = [r['report']['accuracy'] for r in results.values()]
f1_means    = [r['cv_mean'] for r in results.values()]
f1_stds     = [r['cv_std']  for r in results.values()]

x     = np.arange(len(model_names))
width = 0.35
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (test)',
               color='#42A5F5', edgecolor='white')
bars2 = ax.bar(x + width/2, f1_means, width, yerr=f1_stds,
               label='F1-score (CV-5)', color='#66BB6A',
               edgecolor='white', capsize=5)
ax.bar_label(bars1, fmt='%.3f', padding=3, fontsize=10)
ax.bar_label(bars2, fmt='%.3f', padding=3, fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_title("Figure 5 — Comparaison des Modèles ML", fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig("fig5_comparaison.png", dpi=150, bbox_inches='tight')
plt.show()

# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  RÉSULTATS FINAUX")
print("=" * 65)
for name, res in results.items():
    print(f"  {name:<20} | Acc: {res['report']['accuracy']:.3f}"
          f" | F1-CV: {res['cv_mean']:.3f} ± {res['cv_std']:.3f}")
print("\n  Figures sauvegardées :")
for i, f in enumerate(['fig1_signaux.png','fig2_features.png',
                        'fig3_confusion.png','fig4_importance.png',
                        'fig5_comparaison.png'], 1):
    print(f"    [{i}] {f}")
print("=" * 65)
