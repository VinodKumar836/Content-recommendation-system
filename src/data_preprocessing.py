import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# 1. Modular Data Loading
def load_data(path):
    return pd.read_csv(path)

# 2. Modular Missing Value Handling (Using your exact median approach)
def handle_missing_values(df):
    numeric_cols = ['danceability', 'energy', 'acousticness', 'tempo']
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    return df

# 3. Modular Feature Scaling
def scale_features(df):
    feature_cols = ['danceability', 'energy', 'acousticness', 'tempo']
    
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[feature_cols])
    
    # Save the scaler rules for our Streamlit app
    joblib.dump(scaler, "models/scaler.pkl")
    
    # Add the scaled coordinates into the dataframe
    for i, col in enumerate(feature_cols):
        df[f'scaled_{col}'] = scaled_array[:, i]
    return df

# 4. Orchestration Function (Chaining steps together)
def preprocess_data(path):
    df = load_data(path)
    df = handle_missing_values(df)
    df = scale_features(df)
    
    # Keep processed data stored at the required location
    df.to_csv("data/processed/processed_data.csv", index=False)
    print("✅ Preprocessing complete!")
    return df

