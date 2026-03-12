"""
Module de visualisation pour le modèle de prédiction du diabète
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (confusion_matrix, roc_curve, auc, 
                             precision_recall_curve, average_precision_score)
import shap

# =============================================================================
# CONFIGURATION
# =============================================================================
VISUALIZATION_DIR = Path("src/visualizations")
VISUALIZATION_DIR.mkdir(exist_ok=True)

# =============================================================================
# VISUALISATION DES DONNÉES
# =============================================================================

def plot_feature_distributions(df, target_col='Outcome', save_path=None):
    """Plot les distributions des features par classe"""
    feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(feature_cols):
        if col in df.columns:
            sns.kdeplot(data=df, x=col, hue=target_col, ax=axes[idx], fill=True, alpha=0.5)
            axes[idx].set_title(f'Distribution de {col}')
            axes[idx].set_xlabel('')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

def plot_correlation_matrix(df, save_path=None):
    """Plot la matrice de corrélation"""
    plt.figure(figsize=(12, 10))
    
    # Calcul de la corrélation
    corr_matrix = df.corr()
    
    # Heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('Matrice de Corrélation', fontsize=16, pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

def plot_target_distribution(df, target_col='Outcome', save_path=None):
    """Plot la distribution de la cible"""
    plt.figure(figsize=(8, 6))
    
    df[target_col].value_counts().plot(kind='bar', color=['#2ecc71', '#e74c3c'])
    plt.title('Distribution de la Cible', fontsize=16)
    plt.xlabel('Classe')
    plt.ylabel('Nombre d\'échantillons')
    plt.xticks([0, 1], ['Non-Diabétique', 'Diabétique'])
    
    # Ajouter les pourcentages
    total = len(df)
    for i, v in enumerate(df[target_col].value_counts().values):
        plt.text(i, v + 10, f'{v/total*100:.1f}%', ha='center', fontsize=12)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

# =============================================================================
# VISUALISATION DES PERFORMANCES
# =============================================================================

def plot_confusion_matrix(y_true, y_pred, class_names=['Non-Diabétique', 'Diabétique'], 
                          save_path=None):
    """Plot la matrice de confusion"""
    plt.figure(figsize=(8, 6))
    
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Matrice de Confusion', fontsize=16)
    plt.ylabel('Vrai')
    plt.xlabel('Prédit')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

def plot_roc_curve(y_true, y_proba, save_path=None):
    """Plot la courbe ROC"""
    plt.figure(figsize=(8, 6))
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Courbe ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs (FPR)')
    plt.ylabel('Taux de Vrais Positifs (TPR)')
    plt.title('Courbe ROC', fontsize=16)
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()
    
    return roc_auc

def plot_precision_recall_curve(y_true, y_proba, save_path=None):
    """Plot la courbe Precision-Recall"""
    plt.figure(figsize=(8, 6))
    
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)
    
    plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall (AP = {avg_precision:.3f})')
    plt.xlabel('Rappel (Recall)')
    plt.ylabel('Précision (Precision)')
    plt.title('Courbe Precision-Recall', fontsize=16)
    plt.legend(loc='lower left')
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()
    
    return avg_precision

# =============================================================================
# VISUALISATION SHAP
# =============================================================================

def plot_shap_summary(shap_values, X_test, feature_names, save_path=None):
    """Plot le summary plot SHAP"""
    plt.figure(figsize=(12, 8))
    
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title('Importance des Features (SHAP)', fontsize=16)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

def plot_shap_waterfall(shap_values, instance_idx=0, save_path=None):
    """Plot le waterfall plot SHAP pour une instance"""
    plt.figure(figsize=(12, 6))
    
    shap.plots.waterfall(shap_values[instance_idx], show=False)
    plt.title(f'Explication de la Prédiction (Instance {instance_idx})', fontsize=16)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

def plot_shap_beeswarm(shap_values, X_test, feature_names, save_path=None):
    """Plot le beeswarm plot SHAP"""
    plt.figure(figsize=(12, 8))
    
    shap.plots.beeswarm(shap_values, show=False)
    plt.title('Distribution SHAP Values', fontsize=16)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

# =============================================================================
# VISUALISATION DES COEFFICIENTS (LOGISTIC REGRESSION)
# =============================================================================

def plot_logistic_coefficients(coefficients, feature_names, save_path=None):
    """Plot les coefficients de la régression logistique"""
    plt.figure(figsize=(12, 6))
    
    # Créer un DataFrame pour le tri
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients
    })
    coef_df = coef_df.sort_values('Coefficient', key=abs, ascending=False)
    
    # Couleurs basées sur le signe
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in coef_df['Coefficient']]
    
    plt.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors)
    plt.axvline(x=0, color='black', linestyle='--', linewidth=2)
    plt.xlabel('Coefficient')
    plt.title('Coefficients de la Régression Logistique', fontsize=16)
    plt.grid(axis='x', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualisation sauvegardée: {save_path}")
    
    plt.show()

# =============================================================================
# VISUALISATION COMPLÈTE
# =============================================================================

def create_all_visualizations(model, X_train, X_test, y_train, y_test, y_pred, y_proba, 
                               feature_names, df=None):
    """Crée toutes les visualisations"""
    print("\n" + "=" * 80)
    print("GÉNÉRATION DES VISUALISATIONS")
    print("=" * 80)
    
    # Matrice de confusion
    plot_confusion_matrix(
        y_test, y_pred, 
        save_path=VISUALIZATION_DIR / "confusion_matrix.png"
    )
    
    # Courbe ROC
    plot_roc_curve(
        y_test, y_proba, 
        save_path=VISUALIZATION_DIR / "roc_curve.png"
    )
    
    # Courbe Precision-Recall
    plot_precision_recall_curve(
        y_test, y_proba, 
        save_path=VISUALIZATION_DIR / "precision_recall_curve.png"
    )
    
    # SHAP (si installé)
    try:
        import shap
        explainer = shap.Explainer(model, X_train)
        shap_values = explainer(X_test)
        
        plot_shap_summary(
            shap_values, X_test, feature_names,
            save_path=VISUALIZATION_DIR / "shap_summary.png"
        )
        
        plot_shap_waterfall(
            shap_values, instance_idx=0,
            save_path=VISUALIZATION_DIR / "shap_waterfall.png"
        )
        
        plot_shap_beeswarm(
            shap_values, X_test, feature_names,
            save_path=VISUALIZATION_DIR / "shap_beeswarm.png"
        )
        
    except ImportError:
        print("⚠ SHAP non installé. Installez-le avec: pip install shap")
    
    # Coefficients (pour Logistic Regression)
    if hasattr(model.named_steps['model'], 'coef_'):
        coefficients = model.named_steps['model'].coef_[0]
        plot_logistic_coefficients(
            coefficients, feature_names,
            save_path=VISUALIZATION_DIR / "logistic_coefficients.png"
        )
    
    # Distributions des features (si df fourni)
    if df is not None:
        plot_feature_distributions(
            df, 
            save_path=VISUALIZATION_DIR / "feature_distributions.png"
        )
        
        plot_correlation_matrix(
            df, 
            save_path=VISUALIZATION_DIR / "correlation_matrix.png"
        )
        
        plot_target_distribution(
            df, 
            save_path=VISUALIZATION_DIR / "target_distribution.png"
        )
    
    print("\n✓ Toutes les visualisations ont été générées!")
    print(f"✓ Dossier de sauvegarde: {VISUALIZATION_DIR.absolute()}")

if __name__ == "__main__":
    # Exemple d'utilisation
    print("Ce module doit être importé depuis train_model.py")
    print("Exemple: from src.visualization import create_all_visualizations")