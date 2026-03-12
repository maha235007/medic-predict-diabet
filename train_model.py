"""
Script d'entraînement pour le modèle de prédiction du diabète
Version corrigée et améliorée
"""

import pandas as pd
import numpy as np
import pickle
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, auc, 
                             accuracy_score, precision_score, recall_score, f1_score,
                             precision_recall_curve, average_precision_score, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_PATH = Path("data/diabetes.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

# =============================================================================
# CHARGEMENT ET PRÉTRAITEMENT DES DONNÉES
# =============================================================================

def load_data(filepath='data/diabetes.csv'):
    """Charge les données"""
    print("=" * 80)
    print("CHARGEMENT DES DONNÉES")
    print("=" * 80)
    df = pd.read_csv(filepath)
    print(f"✓ Shape du dataset: {df.shape}")
    print(f"✓ Distribution de la cible:\n{df['Outcome'].value_counts()}")
    print(f"✓ Pourcentage de diabétiques: {df['Outcome'].mean()*100:.2f}%")
    return df

def preprocess_data(df):
    """Prétraitement des données"""
    print("\n" + "=" * 80)
    print("PRÉTRAITEMENT DES DONNÉES")
    print("=" * 80)
    
    df_clean = df.copy()
    
    # Remplacement des 0 par NaN
    cols_zero_as_nan = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_zero_as_nan:
        zeros_count = (df_clean[col] == 0).sum()
        if zeros_count > 0:
            print(f"  {col}: {zeros_count} zéros remplacés par NaN")
            df_clean[col] = df_clean[col].replace(0, np.nan)
    
    # Imputation des valeurs manquantes
    df_clean[cols_zero_as_nan] = df_clean[cols_zero_as_nan].fillna(df_clean[cols_zero_as_nan].median())
    
    # Feature Engineering
    df_clean['Glucose_Insulin_Ratio'] = df_clean['Glucose'] / (df_clean['Insulin'] + 1)
    df_clean['BMI_Age_Ratio'] = df_clean['BMI'] / (df_clean['Age'] + 1)
    
    print(f"✓ Prétraitement terminé")
    print(f"✓ Nouvelles features créées: Glucose_Insulin_Ratio, BMI_Age_Ratio")
    
    return df_clean

def prepare_features(df):
    """Prépare les features et la cible"""
    feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age',
                    'Glucose_Insulin_Ratio', 'BMI_Age_Ratio']
    
    # Vérifier quelles colonnes existent
    available_cols = [col for col in feature_cols if col in df.columns]
    
    X = df[available_cols]
    y = df['Outcome']
    
    print(f"\n✓ Features utilisées: {len(available_cols)}")
    print(f"✓ Shape X: {X.shape}, Shape y: {y.shape}")
    
    return X, y, available_cols

# =============================================================================
# ENTRAÎNEMENT ET OPTIMISATION
# =============================================================================

def train_and_optimize(X_train, X_test, y_train, y_test):
    """Entraîne et optimise le modèle"""
    print("\n" + "=" * 80)
    print("ENTRAÎNEMENT ET OPTIMISATION DU MODÈLE")
    print("=" * 80)
    
    # Pipeline avec preprocessing
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Grid Search
    param_grid = {
        'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'model__penalty': ['l1', 'l2'],
        'model__solver': ['liblinear', 'saga'],
        'model__class_weight': ['balanced', None]
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=cv, 
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\n✓ Meilleurs paramètres: {grid_search.best_params_}")
    print(f"✓ Meilleur score ROC-AUC (CV): {grid_search.best_score_:.4f}")
    
    # Comparaison avec Random Forest
    rf_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
    ])
    rf_pipeline.fit(X_train, y_train)
    
    results = []
    for name, model in [('Logistic Regression', grid_search.best_estimator_), 
                        ('Random Forest', rf_pipeline)]:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        })
        
        print(f"\n{name}:")
        print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
        print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"  Recall:    {recall_score(y_test, y_pred):.4f}")
        print(f"  F1-Score:  {f1_score(y_test, y_pred):.4f}")
        print(f"  ROC-AUC:   {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    results_df = pd.DataFrame(results)
    best_model_name = results_df.loc[results_df['ROC-AUC'].idxmax(), 'Model']
    print(f"\n✓ Meilleur modèle: {best_model_name}")
    
    return grid_search.best_estimator_, results_df

# =============================================================================
# ÉVALUATION DU MODÈLE
# =============================================================================

def evaluate_model(model, X_test, y_test):
    """Évalue le modèle"""
    print("\n" + "=" * 80)
    print("ÉVALUATION DU MODÈLE")
    print("=" * 80)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Diabétique', 'Diabétique']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return y_pred, y_proba

# =============================================================================
# SAUVEGARDE DU MODÈLE
# =============================================================================

def save_model(model, feature_names):
    """Sauvegarde le modèle et les métadonnées"""
    print("\n" + "=" * 80)
    print("SAUVEGARDE DU MODÈLE")
    print("=" * 80)
    
    # Sauvegarde du modèle
    model_path = MODEL_DIR / "diabetes-prediction-model.joblib"
    joblib.dump(model, model_path)
    print(f"✓ Modèle sauvegardé: {model_path}")
    
    # Sauvegarde des feature names
    features_path = MODEL_DIR / "feature_names.pkl"
    with open(features_path, 'wb') as f:
        pickle.dump(feature_names, f)
    print(f"✓ Feature names sauvegardés: {features_path}")
    
    # Sauvegarde des coefficients (pour Logistic Regression)
    if hasattr(model.named_steps['model'], 'coef_'):
        coef_path = MODEL_DIR / "model_coefficients.pkl"
        coefficients = {
            'feature_names': feature_names,
            'coefficients': model.named_steps['model'].coef_[0],
            'intercept': model.named_steps['model'].intercept_[0]
        }
        with open(coef_path, 'wb') as f:
            pickle.dump(coefficients, f)
        print(f"✓ Coefficients sauvegardés: {coef_path}")
    
    return model_path

# =============================================================================
# EXÉCUTION PRINCIPALE
# =============================================================================

def main():
    """Fonction principale"""
    print("\n" + "=" * 80)
    print("ENTRAÎNEMENT DU MODÈLE DE PRÉDICTION DU DIABÈTE")
    print("=" * 80)
    
    # Chargement des données
    df = load_data()
    
    # Prétraitement
    df = preprocess_data(df)
    
    # Préparation des features
    X, y, feature_names = prepare_features(df)
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\n✓ Train: {X_train.shape[0]} samples")
    print(f"✓ Test:  {X_test.shape[0]} samples")
    
    # Entraînement et optimisation
    best_model, results_df = train_and_optimize(X_train, X_test, y_train, y_test)
    
    # Évaluation
    y_pred, y_proba = evaluate_model(best_model, X_test, y_test)
    
    # Sauvegarde
    model_path = save_model(best_model, feature_names)
    
    print("\n" + "=" * 80)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("=" * 80)
    
    return best_model, X_test, y_test, y_pred, y_proba

if __name__ == "__main__":
    best_model, X_test, y_test, y_pred, y_proba = main()