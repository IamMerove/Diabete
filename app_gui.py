import streamlit as st
import requests 

# --- CONFIGURATION ---
# L'URL où tourne  API FastAPI
FASTAPI_ENDPOINT = "https://diabete-1.onrender.com/predict"

st.set_page_config(page_title="Diabète Predictor", layout="wide")

# --- TITRE ET DESCRIPTION ---
st.title("🩺 API de Prédiction du Diabète")
st.markdown("Entrez les 16 caractéristiques d'un patient pour obtenir une prédiction immédiate de notre modèle de Machine Learning.")

# --- CRÉATION DU FORMULAIRE D'ENTRÉE ---

# Création des colonnes pour une meilleure esthétique
col1, col2, col3 = st.columns(3)

# Variable numérique
with col1:
    age = st.slider("Age", 20, 80, 45, 1)

# Variables binaires (réparties sur les colonnes)
with col1:
    st.subheader("Symptômes Principaux (0=Non, 1=Oui)")
    gender = st.selectbox("Gender (Male=1, Female=0)", options=[1, 0])
    polyuria = st.selectbox("Polyuria", options=[0, 1])
    polydipsia = st.selectbox("Polydipsia", options=[0, 1])
    sudden_weight_loss = st.selectbox("Perte de Poids Soudaine (sudden_weight_loss)", options=[0, 1])
    weakness = st.selectbox("Faiblesse (weakness)", options=[0, 1])
    

with col2:
    st.subheader("Autres Symptômes (0=Non, 1=Oui)")
    polyphagia = st.selectbox("Polyphagia", options=[0, 1])
    genital_thrush = st.selectbox("Mycose Génitale (genital_thrush)", options=[0, 1])
    visual_blurring = st.selectbox("Vision Floue (visual_blurring)", options=[0, 1])
    itching = st.selectbox("Démangeaisons (itching)", options=[0, 1])
    irritability = st.selectbox("Irritabilité (irritability)", options=[0, 1]) # Nom corrigé
    
with col3:
    st.subheader("Conditions Physiques (0=Non, 1=Oui)")
    delayed_healing = st.selectbox("Guérison Retardée (delayed_healing)", options=[0, 1])
    partial_paresis = st.selectbox("Parésie Partielle (partial_paresis)", options=[0, 1])
    muscle_stiffness = st.selectbox("Raideur Musculaire (muscle_stiffness)", options=[0, 1])
    alopecia = st.selectbox("Alopécie (Alopecia)", options=[0, 1])
    obesity = st.selectbox("Obésité (Obesity)", options=[0, 1])


# --- LOGIQUE D'ENVOI DE LA REQUÊTE ---
# Tout le code de prédiction est regroupé dans ce seul bloc 'if'
if st.button("Obtenir la Prédiction", type="primary"):
    
    # 1. Préparer le corps de la requête (payload) au format JSON
    # Les 16 clés DOIVENT CORRESPONDRE exactement au modèle PatientFeatures de main.py
    payload = {
        "Age": age,
        "Gender": gender,
        "Polyuria": polyuria,
        "Polydipsia": polydipsia,
        "sudden_weight_loss": sudden_weight_loss,
        "weakness": weakness,
        "Polyphagia": polyphagia,
        "genital_thrush": genital_thrush,
        "visual_blurring": visual_blurring,
        "itching": itching,
        "irritability": irritability,
        "delayed_healing": delayed_healing,
        "partial_paresis": partial_paresis,
        "muscle_stiffness": muscle_stiffness,
        "Alopecia": alopecia,
        "Obesity": obesity
    }
    
    # Affichage du JSON envoyé (pour le débogage)
    st.info("JSON envoyé à l'API (à vérifier avec main.py) :")
    st.json(payload)
    
    # 2. Envoyer la requête POST à l'API
    try:
        response = requests.post(FASTAPI_ENDPOINT, json=payload, timeout=10)
        
        # 3. Gérer l'erreur 422 (Validation)
        if response.status_code == 422:
            st.error("Erreur de Validation (422) : Les données envoyées ne correspondent pas au format attendu.")
            st.subheader("Détails de l'Erreur de Validation (Vérifiez les noms des 16 variables dans main.py)")
            st.json(response.json())
            st.stop() # <-- CORRECTION : Arrête l'exécution du script Streamlit ici
        
        response.raise_for_status() # Lève une exception pour les autres erreurs HTTP (5xx, 404, etc.)

        # 4. Traiter la réponse (Statut 200 OK)
        prediction_result = response.json().get("prediction")
        
        # 5. Afficher le résultat
        st.subheader("Résultat de la Prédiction")
        if prediction_result == "Positif":
            st.error(f"Le modèle prédit : **{prediction_result}** pour le diabète. (Risque Élevé)")
        else:
            st.success(f"Le modèle prédit : **{prediction_result}** pour le diabète. (Risque Faible)")
            
    except requests.exceptions.RequestException as e:
        st.error(f"Erreur de connexion à l'API : {e}")
        st.warning("Assurez-vous que votre serveur Uvicorn (FastAPI) tourne sur http://127.0.0.1:8000.")
