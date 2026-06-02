import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load trained models and processed dataset
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
df = pd.read_csv("data/processed/processed_data.csv")

st.title("🎵 AcousticMatch Recommender")
st.markdown("Adjust the slider traits and use the sidebar text filters to find your perfect track match.")
st.markdown("---")


# 3. MAIN PAGE NUMERICAL INPUTS (Used upstream for KNN Math)
popularity = st.slider("Popularity (0 = Indie, 100 = Mainstream)", 0, 100, 50)
danceability = st.slider("Danceability", 0.0, 1.0, 0.5, 0.01)
energy = st.slider("Energy Vibe", 0.0, 1.0, 0.5, 0.01)
loudness = st.number_input("Loudness (Decibels, e.g. -60.0 to 0.0)", min_value=-60.0, max_value=0.0, value=-12.0)
tempo = st.number_input("Tempo (BPM Speed)", min_value=50.0, max_value=220.0, value=120.0)

# 4. TWO-STAGE SEARCH AND FILTER LOGIC
if st.button('Find Recommendations', type="primary"):
    
    # ─── STAGE 1: THE KNN VECTOR MATH POOL ───
    # We pack EXACTLY the 5 numbers the model expects. No text strings cross this line.
    input_data = np.array([[popularity, danceability, energy, loudness, tempo]])
    scaled_data = scaler.transform(input_data)
    
    # Query the KD-Tree model index to grab the 100 closest acoustic tracks
    distances, indices = model.kneighbors(scaled_data)
    
    
    flat_indices = indices.flatten()
    flat_distances = distances.flatten()
    
    # Build the initial candidate pool dataframe
    pool_df = df.iloc[flat_indices].copy()
    pool_df['Match Confidence'] = [f"{(1 / (1 + dist)) * 100:.1f}% Match" for dist in flat_distances]
    
    
        
    # 5. DISPLAY RESULTS
    if pool_df.empty:
        st.warning("⚠️ No tracks found matching that specific genre or artist inside this acoustic cluster. Try loosening your sidebar filters!")
    else:
        output_table = pool_df[['track_name', 'artists', 'track_genre', 'Match Confidence', 'popularity', 'tempo']]
        output_table.columns = ['Track Name', 'Artists', 'Genre', 'Match Confidence', 'Popularity', 'Tempo (BPM)']
        
        st.success(f"✨ Found {len(output_table.head(5))} highly targeted matching tracks!")
        # Display the top 5 closest items that survived the filtering stage
        st.dataframe(output_table.head(5).reset_index(drop=True), use_container_width=True)