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

## 🎓 RÉPONSES AUX QUESTIONS DU TP

### Partie A - Questions 1

**Combien de classes ?**
→ 2 classes : <=50K et >50K

**Combien de caractéristiques ?**
→ 14 caractéristiques (13 descriptives + 1 cible)

**Types de variables ?**
→ Numériques : age, education-num, capital-gain, capital-loss, hours-per-week
→ Catégorielles : workclass, education_level, marital-status, occupation, etc.

**Combien d'instances ?**
→ 45,222 instances (environ)

**Distribution des classes ?**
→ Déséquilibré (~75% <=50K, ~25% >50K)

### Partie B - Questions

**Score KNN en apprentissage et test ?**
→ Train : ~85-90%
→ Test : ~80-85%
→ Le modèle généralise bien (peu d'overfitting)

**Influence de k ?**
→ k petit (1-3) : overfitting, performances instables
→ k optimal : 5-15
→ k grand (>20) : underfitting, trop de lissage

**Meilleur modèle ?**
→ Random Forest ou Gradient Boosting obtiennent généralement les meilleurs scores (~85-87%)

### Partie C - Questions

**Meilleur classifieur constant ?**
→ Prédire toujours la classe majoritaire (<=50K)
→ Précision : ~75% (baseline à battre)

**Meilleur max_depth ?**
→ Généralement entre 10-20
→ Trouvé par GridSearchCV

### Partie D - Questions

**Bagging vs Random Forest ?**
→ Bagging : toutes les features (max_features=None)
→ RF : sous-ensemble aléatoire de features
→ RF souvent meilleur car réduit la corrélation entre arbres

**Score OOB vs Test ?**
→ Très proches (diff < 1%)
→ OOB = bonne estimation sans validation croisée

### Partie E - Questions

**Paramètres AdaBoost ?**
→ learning_rate = 1.0
→ loss = 'exponential'

**Choix de B optimal ?**
→ Utiliser early_stopping
→ Généralement 100-200 arbres suffisent

### Partie F - Questions

**Variables importantes ?**
→ capital-gain, education-num, age, hours-per-week
→ Consensus entre tous les modèles

### Partie G - Questions

**Prédire un score ?**
→ Utiliser `predict_proba()`
→ Retourne probabilités pour chaque classe

**Meilleur modèle selon AUC ?**
→ Généralement Gradient Boosting (AUC ~0.90-0.92)

---

## 💡 CONSEILS D'UTILISATION

### Pour Votre Rapport

1. **Partie A** : Capturez les graphiques et statistiques
2. **Partie B** : Incluez le graphique d'influence de k
3. **Partie C** : Montrez l'arbre de décision visualisé
4. **Partie D** : Graphique B vs Performance
5. **Partie E** : Résultats GridSearch
6. **Partie F** : Top 15 features
7. **Partie G** : Courbes ROC avec AUC
8. **Partie H** : Confirmez la sauvegarde du modèle

### Pour une Présentation

1. Commencez par la description des données (A)
2. Montrez la comparaison des modèles (B)
3. Expliquez l'optimisation (C, D, E)
4. Montrez les features importantes (F)
5. Concluez avec les courbes ROC (G)

### Pour Comprendre

- Testez différents paramètres
- Observez l'impact sur les scores
- Comparez Train vs Test (overfitting ?)
- Analysez les matrices de confusion

---

## 🐛 RÉSOLUTION DE PROBLÈMES

### ❌ "FileNotFoundError: census.csv"
**Solution** : Mettez census.csv dans le même dossier que app_census.py

### ❌ "ModuleNotFoundError"
**Solution** : 
```bash
pip install streamlit pandas scikit-learn matplotlib seaborn
```

### ❌ L'application est lente
**Solution** : C'est normal pour GridSearchCV et les grosses forêts aléatoires. Patience !

### ❌ Erreur de mémoire
**Solution** : Réduisez la taille de la grille dans GridSearchCV ou le nombre d'arbres

---

## 📈 RÉSULTATS ATTENDUS

### Performances Typiques

| Modèle | Accuracy | AUC |
|--------|----------|-----|
| Baseline | ~75% | 0.50 |
| KNN | ~82% | 0.85 |
| Decision Tree | ~82% | 0.80 |
| Random Forest | ~85% | 0.90 |
| Gradient Boosting | ~86% | 0.92 |

### Temps d'Exécution

- KNN : < 10 secondes
- Decision Tree : < 5 secondes
- Random Forest (100 arbres) : ~30 secondes
- Gradient Boosting : ~1 minute
- GridSearchCV RF : ~5 minutes
- GridSearchCV GB : ~10 minutes

---

## ✅ CHECKLIST FINALE

### Avant de Rendre le TP

- [ ] Toutes les sections A à H fonctionnent
- [ ] Screenshots des résultats importants
- [ ] Modèle sauvegardé en .pkl
- [ ] Graphiques exportés
- [ ] Commentaires ajoutés dans le rapport
- [ ] Réponses aux questions documentées
- [ ] Code commenté et propre

---

## 🎉 FÉLICITATIONS !

Vous avez maintenant une application complète qui :
- ✅ Répond à TOUTES les questions du TP
- ✅ Implémente TOUTES les méthodes demandées
- ✅ Produit TOUS les graphiques nécessaires
- ✅ Sauvegarde le modèle pour le déploiement

**Prêt pour la notation ! 🚀**

---

## 📞 AIDE SUPPLÉMENTAIRE

Si vous avez des questions sur une section spécifique :

1. Lisez les info-bulles (ℹ️) dans l'application
2. Consultez ce guide
3. Testez avec différents paramètres
4. Observez les graphiques générés

**Bon courage pour votre TP ! 🎓**
