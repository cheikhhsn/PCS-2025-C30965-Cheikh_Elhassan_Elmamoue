# Mini Projet — Détection de Stress Environnemental des Plantes
### par Apprentissage Automatique sur Signaux Électrophysiologiques

---

## Contexte

Les plantes réagissent aux changements de leur environnement (chaleur, vent, lumière)
en produisant des **signaux électriques** mesurables, comme un électrocardiogramme
mais pour les plantes.

Ce projet utilise le dataset **PhytoNodes** — des enregistrements réels de signaux
électrophysiologiques de plantes capturés par des capteurs IoT (Raspberry Pi) —
pour entraîner des modèles d'intelligence artificielle capables de **détecter
automatiquement le type de stress** subi par la plante.

---

## Objectif

> Étant donné le signal électrique d'une plante, l'IA peut-elle deviner
> si la plante est soumise à de la chaleur, du vent, ou aucun stimulus ?

---

## Les 3 classes du problème

| Classe | Description |
|--------|-------------|
| **NoStimulus** | Plante au repos, sans aucun stimulus |
| **Temp** | Plante soumise à un stimulus thermique (chaleur) |
| **Wind** | Plante soumise à un stimulus de vent |

---

## Structure du projet

```
mini_projet/
├── mini_projet_classification.py   # Script principal
├── requirements.txt                # Bibliothèques nécessaires
├── README.md                       # Ce fichier
│
├── dataset/                        # Données utilisées
│   ├── NoStimulus/                 # 30 enregistrements sans stimulus
│   ├── Temp/                       # 30 enregistrements sous chaleur
│   └── Wind/                       # 30 enregistrements sous vent
│
└── figures/                        # Générées automatiquement à l'exécution
    ├── fig1_signaux.png            # Signaux bruts par classe
    ├── fig2_features.png           # Distribution des features
    ├── fig3_confusion.png          # Matrices de confusion
    ├── fig4_importance.png         # Features les plus importantes
    └── fig5_comparaison.png        # Comparaison des modèles
```

---

## Pipeline du programme

```
[1] Chargement       Lit 30 fichiers CSV par classe (90 au total)
        |
[2] Features         Résume chaque enregistrement en 16 chiffres clés
        |              - Domaine temporel  : std, range, énergie, skewness...
        |              - Domaine fréquentiel : FFT, puissance spectrale...
        |
[3] Visualisation    Affiche les signaux et distributions des features
        |
[4] Modèles ML       Entraîne 2 algorithmes :
        |              - Random Forest (100 arbres de décision)
        |              - SVM avec noyau RBF
        |
[5] Évaluation       Accuracy, F1-score, cross-validation 5-fold,
                     matrices de confusion, importance des features
```

---

## Installation et exécution

### 1. Installer les dépendances
```
pip install -r requirements.txt
```

### 2. Lancer le programme
```
python -X utf8 mini_projet_classification.py
```

### 3. Résultats
- Les résultats s'affichent dans le terminal
- Les 5 figures sont sauvegardées automatiquement dans le dossier

---

## Résultats obtenus

| Modèle | Accuracy | F1-score (CV-5) |
|--------|----------|-----------------|
| Random Forest | 0.478 | 0.376 ± 0.033 |
| SVM (RBF) | 0.478 | 0.456 ± 0.052 |

**Observation clé :** La classe Wind est reconnue à 100% par les deux modèles.
Les classes NoStimulus et Temp nécessitent des modèles plus avancés (CNN, LSTM)
pour être mieux distinguées — ce qui fait l'objet de la thèse complète.

---

## Dataset

- **Source :** PhytoNodes Dataset — https://zenodo.org/records/6618131
- **Capteurs :** 2 Raspberry Pi (lrpi0, lrpi1)
- **Fréquence d'échantillonnage :** ~1 mesure / 1.73 secondes
- **Durée par enregistrement :** ~2h10 (~4500 points)
- **Signal analysé :** differential_potential_CH1 et CH2

---

## Dépendances

```
Python >= 3.8
pandas       — manipulation des données
numpy        — calculs numériques
matplotlib   — visualisation
seaborn      — style des graphiques
scikit-learn — algorithmes de Machine Learning
scipy        — traitement du signal (FFT, Welch)
```

---

## Lien avec la thèse

Ce mini projet constitue le **baseline** de la thèse. Les prochaines étapes sont :

1. Segmentation en fenêtres temporelles
2. Deep Learning : 1D-CNN, LSTM, CNN-LSTM hybride
3. Explicabilité : SHAP values, Grad-CAM-1D
4. Intégration dans un Digital Twin de monitoring de plantes
