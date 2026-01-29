# Application Streamlit - TP Census : Méthodes d'Ensemble
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, 
                              BaggingClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             roc_curve, auc, roc_auc_score)
import pickle
import warnings
warnings.filterwarnings('ignore')

# Configuration
st.set_page_config(
    page_title="TP Census - Méthodes d'Ensemble",
    page_icon="📊",
    layout="wide"
)

# Titre
st.title("📊 TP Census : Méthodes d'Ensemble")
st.markdown("### Classification du revenu avec Bagging, Random Forest et Boosting")
st.markdown("---")

# Chargement des données
@st.cache_data
def load_data():
    df = pd.read_csv('census.csv', sep=';')
    # Nettoyer les espaces
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    return df

try:
    df = load_data()
    data_loaded = True
except:
    st.error("⚠️ Fichier 'census.csv' introuvable. Uploadez-le ci-dessous.")
    uploaded_file = st.file_uploader("📁 Uploader census.csv", type=['csv'])
    if uploaded_file:
        df = pd.read_csv(uploaded_file, sep=';')
        df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
        data_loaded = True
    else:
        data_loaded = False

if data_loaded:
    # Sidebar Navigation
    st.sidebar.title("📌 Navigation")
    section = st.sidebar.radio(
        "Choisir une section:",
        ["📊 A. Description & Visualisation",
         "🔍 B. Modèles de Base & KNN",
         "🌳 C. Validation Croisée & Arbres",
         "🌲 D. Bagging & Random Forest",
         "🚀 E. Gradient Boosting",
         "📈 F. Sélection de Variables",
         "📉 G. Courbes ROC & Comparaison",
         "💾 H. Déploiement du Modèle"]
    )
    
    # ========== PARTIE A : DESCRIPTION & VISUALISATION ==========
    if section == "📊 A. Description & Visualisation":
        st.header("📊 A. Description et Visualisation des Données")
        
        tab1, tab2, tab3 = st.tabs(["📋 Info Générales", "📈 Statistiques", "🔵 Visualisations"])
        
        with tab1:
            st.subheader("1️⃣ Informations sur le Dataset")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📏 Nombre d'instances", df.shape[0])
            with col2:
                st.metric("📊 Nombre de features", df.shape[1] - 1)
            with col3:
                n_classes = df['income'].nunique()
                st.metric("🎯 Nombre de classes", n_classes)
            with col4:
                st.metric("💾 Taille mémoire", f"{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            
            st.markdown("---")
            st.subheader("📝 Premières lignes du dataset")
            st.dataframe(df.head(10))
            
            st.markdown("---")
            st.subheader("🔢 Types de variables")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Variables numériques:**")
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                st.write(numeric_cols)
                st.metric("Nombre", len(numeric_cols))
            
            with col2:
                st.write("**Variables catégorielles:**")
                cat_cols = df.select_dtypes(include=['object']).columns.tolist()
                cat_cols.remove('income')
                st.write(cat_cols)
                st.metric("Nombre", len(cat_cols))
            
            st.markdown("---")
            st.subheader("🎯 Distribution de la variable cible (Income)")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Comptage par classe:**")
                counts = df['income'].value_counts()
                st.dataframe(pd.DataFrame({
                    'Classe': counts.index,
                    'Nombre': counts.values,
                    'Pourcentage': (counts.values / len(df) * 100).round(2)
                }))
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                counts.plot(kind='bar', ax=ax, color=['#66b3ff', '#ff9999'])
                ax.set_title('Distribution des Classes Income')
                ax.set_xlabel('Income')
                ax.set_ylabel('Nombre')
                ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
                st.pyplot(fig)
                plt.close()
            
            st.info(f"""
            **Observation:** Le dataset contient **{len(df):,}** instances avec **{len(numeric_cols)}** variables numériques 
            et **{len(cat_cols)}** variables catégorielles. La variable cible 'income' est **déséquilibrée** avec 
            {counts.values[0]} instances de la classe majoritaire.
            """)
        
        with tab2:
            st.subheader("📊 Statistiques Descriptives")
            
            st.write("**Statistiques des variables numériques:**")
            st.dataframe(df.describe())
            
            st.markdown("---")
            st.write("**Valeurs manquantes:**")
            missing = df.isnull().sum()
            missing_df = pd.DataFrame({
                'Variable': missing.index,
                'Valeurs manquantes': missing.values,
                'Pourcentage': (missing.values / len(df) * 100).round(2)
            })
            missing_df = missing_df[missing_df['Valeurs manquantes'] > 0]
            
            if len(missing_df) > 0:
                st.dataframe(missing_df)
            else:
                st.success("✅ Aucune valeur manquante détectée !")
        
        with tab3:
            st.subheader("📈 Visualisations")
            
            # Pairplot option
            st.markdown("#### 1. Nuages de points (Pairplot)")
            
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(numeric_cols) > 0:
                cols_to_plot = st.multiselect(
                    "Sélectionner les variables à visualiser (max 4):",
                    numeric_cols,
                    default=numeric_cols[:min(4, len(numeric_cols))]
                )
                
                if len(cols_to_plot) >= 2 and st.button("🎨 Générer le Pairplot"):
                    with st.spinner("Génération en cours..."):
                        # Créer un échantillon pour accélérer
                        sample_df = df[cols_to_plot + ['income']].sample(min(1000, len(df)))
                        
                        fig = sns.pairplot(sample_df, hue='income', height=2.5, 
                                         diag_kind='kde', plot_kws={'alpha': 0.6})
                        fig.fig.suptitle('Pairplot des variables numériques', y=1.02)
                        st.pyplot(fig.fig)
                        plt.close()
                        
                        st.info("""
                        **Interprétation:** Les nuages de points permettent de visualiser les relations 
                        entre variables et la séparation des classes. Les variables les plus discriminantes 
                        montrent une bonne séparation entre <=50K et >50K.
                        """)
            
            st.markdown("---")
            st.markdown("#### 2. Distribution par catégorie")
            
            cat_cols = df.select_dtypes(include=['object']).columns.tolist()
            if 'income' in cat_cols:
                cat_cols.remove('income')
            
            if len(cat_cols) > 0:
                selected_cat = st.selectbox("Choisir une variable catégorielle:", cat_cols)
                
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                # Graphique 1: Distribution générale
                df[selected_cat].value_counts().head(10).plot(kind='barh', ax=axes[0], color='skyblue')
                axes[0].set_title(f'Top 10 valeurs de {selected_cat}')
                axes[0].set_xlabel('Nombre')
                
                # Graphique 2: Par classe de revenu
                cross_tab = pd.crosstab(df[selected_cat], df['income'])
                cross_tab.head(10).plot(kind='bar', ax=axes[1], stacked=False)
                axes[1].set_title(f'{selected_cat} par Income')
                axes[1].set_xlabel(selected_cat)
                axes[1].set_ylabel('Nombre')
                axes[1].legend(title='Income')
                axes[1].tick_params(axis='x', rotation=45)
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
    
    # ========== PARTIE B : MODÈLES DE BASE & KNN ==========
    elif section == "🔍 B. Modèles de Base & KNN":
        st.header("🔍 B. Apprentissage et Test - KNN & Autres Modèles")
        
        # Preprocessing
        st.subheader("🔧 Préparation des Données")
        
        with st.spinner("Préparation des données..."):
            # Copie du dataframe
            df_prep = df.copy()
            
            # Encoder la variable cible
            le_target = LabelEncoder()
            df_prep['income_encoded'] = le_target.fit_transform(df_prep['income'])
            
            # Séparation features et target
            X = df_prep.drop(['income', 'income_encoded'], axis=1)
            y = df_prep['income_encoded']
            
            # Encoder les variables catégorielles
            X_encoded = X.copy()
            cat_columns = X.select_dtypes(include=['object']).columns
            
            for col in cat_columns:
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X[col].astype(str))
            
            st.success("✅ Données préparées !")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Features après encodage", X_encoded.shape[1])
            with col2:
                st.metric("Mapping cible", f"0: {le_target.classes_[0]}, 1: {le_target.classes_[1]}")
        
        st.markdown("---")
        st.subheader("✂️ Division Train/Test")
        
        test_size = st.slider("Taille du test set (%)", 10, 40, 20) / 100
        random_state = st.number_input("Random State", value=42, min_value=0)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎓 Train", len(X_train))
        with col2:
            st.metric("🧪 Test", len(X_test))
        with col3:
            st.metric("📊 Total", len(df))
        
        st.markdown("---")
        st.subheader("1️⃣ K-Nearest Neighbors (KNN)")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            k_neighbors = st.slider("Nombre de voisins (k)", 1, 30, 5)
            
            if st.button("🚀 Entraîner KNN"):
                with st.spinner("Entraînement KNN..."):
                    knn = KNeighborsClassifier(n_neighbors=k_neighbors)
                    knn.fit(X_train, y_train)
                    
                    # Scores
                    train_score = knn.score(X_train, y_train)
                    test_score = knn.score(X_test, y_test)
                    
                    st.session_state['knn_model'] = knn
                    st.session_state['knn_train_score'] = train_score
                    st.session_state['knn_test_score'] = test_score
                    st.session_state['y_pred_knn'] = knn.predict(X_test)
        
        with col2:
            if 'knn_model' in st.session_state:
                st.success("✅ Modèle KNN entraîné !")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("🎯 Score Train", f"{st.session_state['knn_train_score']*100:.2f}%")
                with col_b:
                    st.metric("🧪 Score Test", f"{st.session_state['knn_test_score']*100:.2f}%")
                
                # Matrice de confusion
                st.markdown("**Matrice de Confusion:**")
                cm = confusion_matrix(y_test, st.session_state['y_pred_knn'])
                
                fig, ax = plt.subplots(figsize=(6, 5))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                           xticklabels=le_target.classes_,
                           yticklabels=le_target.classes_)
                ax.set_title('Matrice de Confusion KNN')
                ax.set_xlabel('Prédictions')
                ax.set_ylabel('Vraies valeurs')
                st.pyplot(fig)
                plt.close()
        
        st.markdown("---")
        st.subheader("2️⃣ Étude de l'influence de k")
        
        if st.button("📊 Tester différentes valeurs de k"):
            k_values = range(1, 31)
            train_scores = []
            test_scores = []
            
            progress_bar = st.progress(0)
            
            for i, k in enumerate(k_values):
                knn_temp = KNeighborsClassifier(n_neighbors=k)
                knn_temp.fit(X_train, y_train)
                train_scores.append(knn_temp.score(X_train, y_train))
                test_scores.append(knn_temp.score(X_test, y_test))
                progress_bar.progress((i + 1) / len(k_values))
            
            # Graphique
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(k_values, train_scores, 'o-', label='Train Score', linewidth=2)
            ax.plot(k_values, test_scores, 's-', label='Test Score', linewidth=2)
            ax.set_xlabel('Nombre de voisins (k)')
            ax.set_ylabel('Accuracy')
            ax.set_title('Influence du paramètre k sur les performances')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close()
            
            best_k = k_values[np.argmax(test_scores)]
            st.success(f"🏆 Meilleur k = {best_k} avec un score test de {max(test_scores)*100:.2f}%")
        
        st.markdown("---")
        st.subheader("3️⃣ Comparaison avec d'autres modèles")
        
        if st.button("🔄 Comparer les modèles"):
            models = {
                'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
                'Logistic Regression': LogisticRegression(max_iter=1000),
                'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
                'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
            }
            
            results = []
            progress_bar = st.progress(0)
            
            for i, (name, model) in enumerate(models.items()):
                with st.spinner(f"Entraînement {name}..."):
                    model.fit(X_train, y_train)
                    train_score = model.score(X_train, y_train)
                    test_score = model.score(X_test, y_test)
                    
                    results.append({
                        'Modèle': name,
                        'Score Train': train_score,
                        'Score Test': test_score,
                        'Overfit': train_score - test_score
                    })
                    
                    progress_bar.progress((i + 1) / len(models))
            
            results_df = pd.DataFrame(results).sort_values('Score Test', ascending=False)
            
            st.dataframe(
                results_df.style.format({
                    'Score Train': '{:.2%}',
                    'Score Test': '{:.2%}',
                    'Overfit': '{:.2%}'
                }).background_gradient(subset=['Score Test'], cmap='Greens')
            )
            
            # Graphique
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(results_df))
            width = 0.35
            
            ax.bar(x - width/2, results_df['Score Train'], width, label='Train', alpha=0.8)
            ax.bar(x + width/2, results_df['Score Test'], width, label='Test', alpha=0.8)
            ax.set_xlabel('Modèles')
            ax.set_ylabel('Accuracy')
            ax.set_title('Comparaison des Modèles')
            ax.set_xticks(x)
            ax.set_xticklabels(results_df['Modèle'], rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            best_model = results_df.iloc[0]
            st.success(f"🏆 **Meilleur modèle:** {best_model['Modèle']} avec {best_model['Score Test']:.2%} de précision")
            
            # Sauvegarder pour les sections suivantes
            st.session_state['X_train'] = X_train
            st.session_state['X_test'] = X_test
            st.session_state['y_train'] = y_train
            st.session_state['y_test'] = y_test
            st.session_state['le_target'] = le_target
    
    # ========== PARTIE C : VALIDATION CROISÉE ==========
    elif section == "🌳 C. Validation Croisée & Arbres":
        st.header("🌳 C. Validation Croisée - Arbres de Décision")
        
        # Vérifier si les données sont prêtes
        if 'X_train' not in st.session_state:
            st.warning("⚠️ Veuillez d'abord exécuter la partie B pour préparer les données.")
            
            # Préparer les données rapidement
            if st.button("🔧 Préparer les données maintenant"):
                df_prep = df.copy()
                le_target = LabelEncoder()
                df_prep['income_encoded'] = le_target.fit_transform(df_prep['income'])
                
                X = df_prep.drop(['income', 'income_encoded'], axis=1)
                y = df_prep['income_encoded']
                
                X_encoded = X.copy()
                cat_columns = X.select_dtypes(include=['object']).columns
                for col in cat_columns:
                    le = LabelEncoder()
                    X_encoded[col] = le.fit_transform(X[col].astype(str))
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X_encoded, y, test_size=0.2, random_state=42, stratify=y
                )
                
                st.session_state['X_train'] = X_train
                st.session_state['X_test'] = X_test
                st.session_state['y_train'] = y_train
                st.session_state['y_test'] = y_test
                st.session_state['le_target'] = le_target
                st.success("✅ Données prêtes !")
                st.rerun()
        else:
            X_train = st.session_state['X_train']
            X_test = st.session_state['X_test']
            y_train = st.session_state['y_train']
            y_test = st.session_state['y_test']
            le_target = st.session_state['le_target']
            
            st.subheader("1️⃣ Classifieur Constant (Baseline)")
            
            # Calculer le baseline
            class_counts = pd.Series(y_train).value_counts()
            majority_class = class_counts.idxmax()
            baseline_accuracy = class_counts.max() / len(y_train)
            
            st.info(f"""
            **Classifieur constant:** Prédire toujours la classe majoritaire (**{le_target.classes_[majority_class]}**)  
            **Précision sur le test:** {baseline_accuracy:.2%}  
            **C'est le score minimum à battre !**
            """)
            
            st.markdown("---")
            st.subheader("2️⃣ Arbre de Décision Simple")
            
            max_depth_simple = st.slider("Profondeur maximale", 2, 20, 5)
            
            if st.button("🌳 Créer l'arbre"):
                dt = DecisionTreeClassifier(max_depth=max_depth_simple, random_state=42)
                dt.fit(X_train, y_train)
                
                train_score = dt.score(X_train, y_train)
                test_score = dt.score(X_test, y_test)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("🎯 Score Train", f"{train_score*100:.2f}%")
                with col2:
                    st.metric("🧪 Score Test", f"{test_score*100:.2f}%")
                
                # Visualisation de l'arbre
                st.markdown("**Visualisation de l'arbre:**")
                
                fig, ax = plt.subplots(figsize=(20, 10))
                plot_tree(dt, ax=ax, filled=True, feature_names=X_train.columns,
                         class_names=le_target.classes_, max_depth=3, fontsize=10)
                ax.set_title(f'Arbre de Décision (profondeur max = {max_depth_simple})')
                st.pyplot(fig)
                plt.close()
                
                st.session_state['dt_simple'] = dt
            
            st.markdown("---")
            st.subheader("3️⃣ Validation Croisée avec GridSearchCV")
            
            st.markdown("""
            La validation croisée permet de trouver les meilleurs hyperparamètres en testant 
            plusieurs combinaisons et en évaluant leur performance moyenne sur plusieurs folds.
            """)
            
            col1, col2 = st.columns(2)
            
            with col1:
                cv_folds = st.selectbox("Nombre de folds", [3, 5, 10], index=1)
                max_depth_range = st.slider(
                    "Plage de profondeur à tester",
                    1, 30, (5, 20)
                )
            
            with col2:
                criterion_options = st.multiselect(
                    "Critères à tester",
                    ['gini', 'entropy'],
                    default=['gini', 'entropy']
                )
                min_samples_split_range = st.slider(
                    "min_samples_split à tester",
                    2, 50, (2, 20)
                )
            
            if st.button("🔍 Lancer GridSearchCV"):
                with st.spinner("Recherche des meilleurs hyperparamètres..."):
                    # Définir la grille de paramètres
                    param_grid = {
                        'max_depth': list(range(max_depth_range[0], max_depth_range[1] + 1, 2)),
                        'criterion': criterion_options,
                        'min_samples_split': list(range(min_samples_split_range[0], 
                                                       min_samples_split_range[1] + 1, 5))
                    }
                    
                    grid_search = GridSearchCV(
                        DecisionTreeClassifier(random_state=42),
                        param_grid,
                        cv=cv_folds,
                        scoring='accuracy',
                        n_jobs=-1,
                        verbose=0
                    )
                    
                    grid_search.fit(X_train, y_train)
                    
                    st.success("✅ GridSearch terminé !")
                    
                    # Meilleurs paramètres
                    st.subheader("🏆 Meilleurs Hyperparamètres")
                    best_params = grid_search.best_params_
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("max_depth", best_params['max_depth'])
                    with col2:
                        st.metric("criterion", best_params['criterion'])
                    with col3:
                        st.metric("min_samples_split", best_params['min_samples_split'])
                    
                    st.metric("🎯 Meilleur Score CV", f"{grid_search.best_score_*100:.2f}%")
                    
                    # Score sur test
                    best_dt = grid_search.best_estimator_
                    test_score = best_dt.score(X_test, y_test)
                    st.metric("🧪 Score Test", f"{test_score*100:.2f}%")
                    
                    # Visualiser les résultats
                    st.markdown("---")
                    st.subheader("📊 Résultats de la Validation Croisée")
                    
                    results_df = pd.DataFrame(grid_search.cv_results_)
                    
                    # Graphique: Score en fonction de max_depth
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    for criterion in criterion_options:
                        mask = results_df['param_criterion'] == criterion
                        depths = results_df[mask]['param_max_depth']
                        scores = results_df[mask]['mean_test_score']
                        ax.plot(depths, scores, 'o-', label=f'criterion={criterion}', linewidth=2, markersize=6)
                    
                    ax.set_xlabel('max_depth')
                    ax.set_ylabel('Mean CV Score')
                    ax.set_title('Score de Validation Croisée en fonction de max_depth')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                    
                    # Sauvegarder le meilleur modèle
                    st.session_state['best_dt'] = best_dt
                    st.session_state['dt_test_score'] = test_score
                    
                    st.success(f"✅ Arbre de décision optimisé sauvegardé ! Score: {test_score:.2%}")
    
    # ========== PARTIE D : BAGGING & RANDOM FOREST ==========
    elif section == "🌲 D. Bagging & Random Forest":
        st.header("🌲 D. Bagging et Random Forest")
        
        if 'X_train' not in st.session_state:
            st.warning("⚠️ Veuillez d'abord préparer les données dans la section B.")
        else:
            X_train = st.session_state['X_train']
            X_test = st.session_state['X_test']
            y_train = st.session_state['y_train']
            y_test = st.session_state['y_test']
            
            tab1, tab2, tab3 = st.tabs(["🎒 Bagging", "🌲 Random Forest", "⚙️ Optimisation RF"])
            
            with tab1:
                st.subheader("🎒 Bagging (Bootstrap Aggregating)")
                
                st.info("""
                **Bagging** utilise Random Forest avec `max_features=n_features` (toutes les features).  
                C'est équivalent à agréger plusieurs arbres de décision entraînés sur des échantillons bootstrap.
                """)
                
                n_estimators = st.slider("Nombre d'arbres (B)", 10, 500, 100, 10)
                
                if st.button("🚀 Entraîner Bagging"):
                    results = []
                    
                    # Tester différentes valeurs de B
                    B_values = [10, 25, 50, 75, 100, 150, 200]
                    
                    progress_bar = st.progress(0)
                    
                    for i, B in enumerate(B_values):
                        # Bagging = Random Forest avec max_features = 'sqrt' → 'auto' pour tout
                        rf_bagging = RandomForestClassifier(
                            n_estimators=B,
                            max_features=None,  # Utilise toutes les features = Bagging
                            random_state=42,
                            oob_score=True,
                            n_jobs=-1
                        )
                        
                        rf_bagging.fit(X_train, y_train)
                        
                        train_score = rf_bagging.score(X_train, y_train)
                        test_score = rf_bagging.score(X_test, y_test)
                        oob_score = rf_bagging.oob_score_
                        
                        results.append({
                            'B': B,
                            'Train Score': train_score,
                            'OOB Score': oob_score,
                            'Test Score': test_score
                        })
                        
                        progress_bar.progress((i + 1) / len(B_values))
                    
                    results_df = pd.DataFrame(results)
                    
                    st.dataframe(
                        results_df.style.format({
                            'Train Score': '{:.4f}',
                            'OOB Score': '{:.4f}',
                            'Test Score': '{:.4f}'
                        }).background_gradient(subset=['Test Score'], cmap='Greens')
                    )
                    
                    # Graphique
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(results_df['B'], results_df['Train Score'], 'o-', label='Train', linewidth=2)
                    ax.plot(results_df['B'], results_df['OOB Score'], 's-', label='OOB', linewidth=2)
                    ax.plot(results_df['B'], results_df['Test Score'], '^-', label='Test', linewidth=2)
                    ax.set_xlabel('Nombre d\'arbres (B)')
                    ax.set_ylabel('Accuracy')
                    ax.set_title('Performance du Bagging en fonction de B')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                    
                    st.success(f"""
                    **Observations:**
                    - Le score OOB est proche du score de test → bonne estimation !
                    - À partir de B={results_df.iloc[-3]['B']}, les performances se stabilisent
                    - Meilleur test score: {results_df['Test Score'].max():.4f}
                    """)
            
            with tab2:
                st.subheader("🌲 Random Forest")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    n_estimators_rf = st.slider("Nombre d'arbres", 10, 300, 100, 10, key='rf_n')
                    max_features_rf = st.selectbox(
                        "max_features (p)",
                        ['sqrt', 'log2', None],
                        format_func=lambda x: f"{x} (toutes)" if x is None else x
                    )
                
                with col2:
                    max_depth_rf = st.slider("Profondeur max", 5, 30, 15, key='rf_depth')
                    min_samples_split_rf = st.slider("min_samples_split", 2, 20, 2, key='rf_split')
                
                if st.button("🚀 Entraîner Random Forest"):
                    with st.spinner("Entraînement en cours..."):
                        rf = RandomForestClassifier(
                            n_estimators=n_estimators_rf,
                            max_features=max_features_rf,
                            max_depth=max_depth_rf,
                            min_samples_split=min_samples_split_rf,
                            random_state=42,
                            oob_score=True,
                            n_jobs=-1
                        )
                        
                        rf.fit(X_train, y_train)
                        
                        train_score = rf.score(X_train, y_train)
                        test_score = rf.score(X_test, y_test)
                        oob_score = rf.oob_score_
                        
                        st.success("✅ Random Forest entraîné !")
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("🎯 Train Score", f"{train_score*100:.2f}%")
                        with col2:
                            st.metric("🎲 OOB Score", f"{oob_score*100:.2f}%")
                        with col3:
                            st.metric("🧪 Test Score", f"{test_score*100:.2f}%")
                        
                        # Comparaison OOB vs Test
                        diff = abs(oob_score - test_score)
                        if diff < 0.01:
                            st.success(f"✅ OOB et Test très proches (diff: {diff:.4f}) - Excellente estimation !")
                        elif diff < 0.02:
                            st.info(f"ℹ️ OOB et Test assez proches (diff: {diff:.4f})")
                        else:
                            st.warning(f"⚠️ Écart significatif OOB-Test (diff: {diff:.4f})")
                        
                        st.session_state['rf_model'] = rf
            
            with tab3:
                st.subheader("⚙️ Optimisation Random Forest avec GridSearch")
                
                st.markdown("Recherche des meilleurs hyperparamètres avec validation croisée.")
                
                B_fixed = st.number_input("Valeur fixe de B (n_estimators)", 50, 200, 100)
                
                if st.button("🔍 Lancer GridSearchCV pour Random Forest"):
                    with st.spinner("Optimisation en cours (peut prendre quelques minutes)..."):
                        param_grid_rf = {
                            'max_features': ['sqrt', 'log2', 0.5],
                            'max_depth': [10, 15, 20, None],
                            'min_samples_split': [2, 5, 10]
                        }
                        
                        grid_rf = GridSearchCV(
                            RandomForestClassifier(n_estimators=B_fixed, random_state=42, n_jobs=-1),
                            param_grid_rf,
                            cv=5,
                            scoring='accuracy',
                            n_jobs=-1
                        )
                        
                        grid_rf.fit(X_train, y_train)
                        
                        st.success("✅ Optimisation terminée !")
                        
                        # Meilleurs paramètres
                        st.subheader("🏆 Meilleurs Hyperparamètres")
                        best_params_rf = grid_rf.best_params_
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("max_features", best_params_rf['max_features'])
                        with col2:
                            st.metric("max_depth", best_params_rf['max_depth'])
                        with col3:
                            st.metric("min_samples_split", best_params_rf['min_samples_split'])
                        
                        best_rf = grid_rf.best_estimator_
                        test_score_rf = best_rf.score(X_test, y_test)
                        
                        st.metric("🎯 Meilleur Score CV", f"{grid_rf.best_score_*100:.2f}%")
                        st.metric("🧪 Score Test", f"{test_score_rf*100:.2f}%")
                        
                        # Sauvegarder
                        st.session_state['best_rf'] = best_rf
                        st.session_state['rf_test_score'] = test_score_rf
                        
                        st.success("✅ Random Forest optimisé sauvegardé !")
    
    # Continuer dans le prochain message...
