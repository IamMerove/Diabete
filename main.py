import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import joblib 

# --- 1. INITIALISATION ---
app = FastAPI(title="API Diabète Predictor")
model = None
MODEL_LOADED = False

# 1.1. Chargement du Modèle 
# Assurez-vous que ce chemin est correct. Si le modèle n'est pas trouvé, vous aurez une autre erreur 500.
try:
    
    model = joblib.load('models/modele_diabete_randomforest.pkl') 
except FileNotFoundError:
    print("ERREUR: Le fichier 'modele_diabete_randomforest.pkl' n'a pas été trouvé. Veuillez vérifier le chemin.")
    model = None 
except Exception as e:
    print(f"Erreur lors du chargement du modèle : {e}")
    model = None


# --- 2. DÉFINITION DU MODÈLE DE DONNÉES  ---
# Ces noms DOIVENT correspondre EXACTEMENT aux clés du dictionnaire 
class PatientFeatures(BaseModel):
    Age: int
    Gender: int 
    Polyuria: int
    Polydipsia: int
    sudden_weight_loss: int 
    weakness: int
    Polyphagia: int
    genital_thrush: int      
    visual_blurring: int
    itching: int            
    irritability: int       
    delayed_healing: int     
    partial_paresis: int    
    muscle_stiffness: int    
    Alopecia: int
    Obesity: int

# --- 3. LISTE DES FEATURES DU MODÈLE  ---

FEATURE_NAMES_MODEL = [
    'Age', 'Gender', 'Polyuria', 'Polydipsia', 
    'sudden weight loss', 
    'weakness', 
    'Polyphagia', 
    'Genital thrush',   
    'visual blurring',  
    'Itching',          
    'Irritability',     
    'delayed healing',  
    'partial paresis',  
    'muscle stiffness', 
    'Alopecia', 'Obesity'
]


# --- 4. POINT DE TERMINAISON DE PRÉDICTION ---

@app.get("/health")
def health_check():
    """
    Vérifie l'état de l'API et si le modèle ML a été chargé avec succès.
    """
    # La réponse retournée par cette fonction est automatiquement convertie en JSON
    return {
        "status": "ok",
        "model_loaded": MODEL_LOADED
    }

@app.post("/predict")
def predict_diabete(data: PatientFeatures):
    if model is None:
        # Renvoie un 500 Server Error si le modèle n'a pas pu être chargé au démarrage
        raise Exception("Le modèle ML n'a pas pu être chargé. Vérifiez le chemin du fichier .pkl.")

    # 1. Convertir les données Pydantic en dictionnaire
    data_dict = data.model_dump()
    
    # 2. Re-mapper les clés du dictionnaire pour correspondre aux noms du modèle 
    mapped_data = {
        'Age': data_dict['Age'],
        'Gender': data_dict['Gender'],
        'Polyuria': data_dict['Polyuria'],
        'Polydipsia': data_dict['Polydipsia'],
        
        
        'sudden weight loss': data_dict['sudden_weight_loss'], 
        'weakness': data_dict['weakness'],
        'Polyphagia': data_dict['Polyphagia'],
        'Genital thrush': data_dict['genital_thrush'],
        'visual blurring': data_dict['visual_blurring'],
        'Itching': data_dict['itching'],
        'Irritability': data_dict['irritability'],
        'delayed healing': data_dict['delayed_healing'],
        'partial paresis': data_dict['partial_paresis'],
        'muscle stiffness': data_dict['muscle_stiffness'],
        
        'Alopecia': data_dict['Alopecia'],
        'Obesity': data_dict['Obesity']
    }
    
    # 3. Créer le DataFrame avec les noms et l'ordre corrects
    df_input = pd.DataFrame([mapped_data])
    
    # 4. Garantir que les colonnes sont exactement dans l'ordre attendu par le modèle
    df_input = df_input[FEATURE_NAMES_MODEL]
    
    # 5. Faire la prédiction
    prediction = model.predict(df_input)
    
    # 6. Formatter la sortie
    result = "Positif" if prediction[0] == 1 else "Negatif"
    
    return {"prediction": result}

import os
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))  # Render fournit un port dynamique
    uvicorn.run("main:app", host="0.0.0.0", port=port)

