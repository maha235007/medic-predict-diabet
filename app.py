"""
Application Streamlit pour la prédiction du diabète
"""

import streamlit as st
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import pickle


# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_DIR = Path("model")

# =============================================================================
# CHARGEMENT DU MODÈLE
# =============================================================================

@st.cache_resource
def load_model():
    """Charge le modèle et les feature names"""
    model_path = MODEL_DIR / "diabetes-prediction-model.joblib"
    features_path = MODEL_DIR / "feature_names.pkl"
    
    model = joblib.load(model_path)
    
    with open(features_path, 'rb') as f:
        feature_names = pickle.load(f)
    
    return model, feature_names

# =============================================================================
# INTERFACE UTILISATEUR
# =============================================================================

def main():
    st.set_page_config(
        page_title="MediPredict - Diabète",
        page_icon="🩺",
        layout="wide"
    )
    
    st.title("🩺 MediPredict - Détection du Diabète")
    st.markdown("""
    **Application de prédiction du risque de diabète** basée sur l'apprentissage automatique.
    
    *Cette application est à titre informatif uniquement. Consultez toujours un professionnel de santé pour un diagnostic médical.*
    """)
    
    # Charger le modèle
    try:
        model, feature_names = load_model()
        st.sidebar.success("✅ Modèle chargé avec succès!")
    except Exception as e:
        st.error(f"❌ Erreur de chargement du modèle: {e}")
        st.stop()
    
    # Sidebar avec les inputs
    st.sidebar.header("Paramètres Médicaux")
    
    input_data = {}
    
    for feature in feature_names:
        if 'Pregnancies' in feature:
            input_data[feature] = st.sidebar.number_input(
                feature, min_value=0, max_value=20, step=1, value=0
            )
        elif 'Ratio' in feature:
            input_data[feature] = st.sidebar.number_input(
                feature, min_value=0.0, max_value=10.0, step=0.01, value=1.0
            )
        else:
            input_data[feature] = st.sidebar.number_input(
                feature, min_value=0.0, step=0.1, value=100.0
            )
    
    # Bouton de prédiction
    if st.button("🔍 Analyser le Risque", type="primary"):
        try:
            # Créer un DataFrame avec les inputs
            input_df = pd.DataFrame([input_data])
            
            # Prédiction
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]
            
            # Affichage des résultats
            st.divider()
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Résultat", 
                    "🟢 Non-Diabétique" if prediction == 0 else "🔴 Diabétique",
                    delta=None
                )
            
            with col2:
                st.metric(
                    "Probabilité", 
                    f"{probability:.2%}",
                    delta=None
                )
            
            with col3:
                risk_level = "Faible" if probability < 0.3 else "Moyen" if probability < 0.6 else "Élevé"
                st.metric(
                    "Niveau de Risque", 
                    risk_level,
                    delta=None
                )
            
            # Barre de progression
            st.subheader("📊 Niveau de Confiance")
            st.progress(probability)
            
            # Interprétation
            st.divider()
            st.subheader("💡 Interprétation")
            
            if probability < 0.3:
                st.info("✅ **Risque faible** - Les paramètres sont dans les normes recommandées.")
            elif probability < 0.6:
                st.warning("⚠️ **Risque modéré** - Une consultation médicale est recommandée.")
            else:
                st.error("🚨 **Risque élevé** - Consultez un professionnel de santé rapidement.")
            
        except Exception as e:
            st.error(f"❌ Erreur lors de la prédiction: {str(e)}")
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <small>
        ⚠️ Cette application est à titre informatif uniquement. 
        Consultez toujours un professionnel de santé pour un diagnostic médical.
        </small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()