# 📚 GUIDE COMPLET - TP CENSUS

## 🎯 Vue d'Ensemble

Application Streamlit complète qui couvre **TOUTES les parties** de votre TP :

✅ **Partie A** : Description et Visualisation des données  
✅ **Partie B** : Modèles de base et KNN  
✅ **Partie C** : Validation croisée et arbres de décision  
✅ **Partie D** : Bagging et Random Forest  
✅ **Partie E** : Gradient Boosting  
✅ **Partie F** : Sélection de variables (Feature Importance)  
✅ **Partie G** : Courbes ROC et comparaison  
✅ **Partie H** : Déploiement du modèle  

---

## 🚀 DÉMARRAGE RAPIDE

### 1. Fichiers nécessaires

Vous avez besoin de **3 fichiers** :
```
📁 Votre dossier/
├── app_census.py          # Application principale
├── census.csv             # Dataset (que vous avez déjà)
├── requirements_census.txt # Dépendances
```

###  2. Installation

```bash
pip install -r requirements_census.txt
```

OU directement :
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

### 3. Lancement

```bash
streamlit run app_census.py
```

✅ L'application s'ouvre automatiquement dans votre navigateur !

---

## 📊 STRUCTURE DE L'APPLICATION

### 📌 Navigation par Sections

L'application est divisée en **8 sections** accessibles via la sidebar :

#### A. Description & Visualisation
- ✅ Informations générales (nombre d'instances, features, classes)
- ✅ Statistiques descriptives
- ✅ Valeurs manquantes
- ✅ **Pairplot** pour visualiser les relations
- ✅ Distribution par catégorie

**Questions répondues:**
- Combien de classes ? → 2 (<=50K et >50K)
- Combien de caractéristiques ? → 14 features
- Combien d'instances ? → 45,222
- Distribution des classes ? → Affichée avec graphiques

#### B. Modèles de Base & KNN
- ✅ Préparation automatique des données (encodage)
- ✅ Division train/test configurable
- ✅ KNN avec k ajustable
- ✅ **Étude de l'influence de k** (graphique)
- ✅ Comparaison avec 5 autres modèles
- ✅ Matrices de confusion

**Résultats attendus:**
- Score KNN : ~80-85%
- Meilleur k : généralement entre 5-15

#### C. Validation Croisée & Arbres
- ✅ Classifieur constant (baseline)
- ✅ Arbre de décision simple avec visualisation
- ✅ **GridSearchCV** pour optimiser les hyperparamètres
- ✅ Graphique des scores en fonction de max_depth
- ✅ Arbre optimisé sauvegardé

**Hyperparamètres testés:**
- max_depth : 5 à 20
- criterion : gini, entropy
- min_samples_split : 2 à 20

#### D. Bagging & Random Forest
- ✅ Bagging avec différentes valeurs de B
- ✅ Comparaison scores (Train, OOB, Test)
- ✅ Random Forest avec max_features configurable
- ✅ **Comparaison OOB vs Test**
- ✅ GridSearchCV pour Random Forest
- ✅ RF optimisé sauvegardé

**Observations:**
- OOB score ≈ Test score → bonne estimation
- Performance se stabilise vers B=100-150

#### E. Gradient Boosting
- ✅ Configuration manuelle des hyperparamètres
- ✅ Early stopping pour trouver B optimal
- ✅ **GridSearchCV** complet
- ✅ Comparaison avec AdaBoost
- ✅ GB optimisé sauvegardé

**Paramètres clés:**
- learning_rate : 0.01 à 0.2
- max_depth : 3 à 7
- n_estimators : 100 à 200

#### F. Sélection de Variables
- ✅ Feature importance pour chaque modèle
- ✅ Tableau comparatif des importances
- ✅ **Top 15 features** visualisées
- ✅ Comparaison entre modèles
- ✅ Consensus des variables importantes

**Variables généralement importantes:**
- capital-gain
- education-num
- age
- hours-per-week

#### G. Courbes ROC & Comparaison
- ✅ Explication predict_proba()
- ✅ **Courbes ROC** pour tous les modèles
- ✅ Calcul de l'AUC
- ✅ Tableau récapitulatif final
- ✅ Identification du meilleur modèle

**Métriques comparées:**
- Accuracy
- AUC
- TPR vs FPR

#### H. Déploiement
- ✅ Sélection du meilleur modèle
- ✅ Affichage des performances
- ✅ **Sauvegarde en .pkl**
- ✅ Bouton de téléchargement
- ✅ Instructions d'utilisation

---
