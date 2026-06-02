import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import joblib

def train_model(df):
   
    user_features=["popularity", "danceability", "energy", "loudness", "tempo"]
    X=df[user_features]
    
    # 2. Complete Dataset Scaling on pure numeric features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Model Initialization
    model = NearestNeighbors(n_neighbors=6, algorithm='kd_tree', metric='minkowski', p=2)
    model.fit(X_scaled)

    # 4. Serialize production artifacts
    joblib.dump(model, "models/model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    
    return model, X_scaled, df
