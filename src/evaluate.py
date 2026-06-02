import time
import numpy as np
import pandas as pd

# Evaluation function that matches your exact input variable control structure
def evaluate_model(model, X_scaled, df):
    print("\n Model evaluation")
    print("*******************")
    
    # 1. LATENCY BENCHMARK
    # Pick a random track row index from the dataset to use as our search query
    random_index = np.random.randint(0, len(X_scaled))
    target_vector = X_scaled[random_index].reshape(1, -1)
    
    # Measure exactly how long the KD-Tree takes to search the dataset coordinates
    start_time = time.perf_counter()
    distances, indices = model.kneighbors(target_vector)
    end_time = time.perf_counter()
    
    latency_ms = (end_time - start_time) * 1000
    print(f"Query Search Latency: {latency_ms:.4f} ms")
    print("Optimization Backend: KD-Tree Index Tree")
    
    # 2. MATCH VALIDATION REPORT
    print("\n Recommendation Sanity Check")
    print("============================")
    
    # Extract the seed track information
    seed_track = df.iloc[random_index]
    print(f"Seed Track: '{seed_track['track_name']}' by {seed_track['artists']}")
    print(f"├─ Danceability: {seed_track['danceability']:.2f}")
    print(f"└─ Tempo (BPM) : {seed_track['tempo']:.1f}")
    print("-" * 40)
    
    # Extract and display the neighbors found by the algorithm
    flat_indices = indices.flatten()[1:] # Skip index 0 (the track finding itself)
    flat_distances = distances.flatten()[1:]
    
    print("Top K-Nearest Neighbors Returned:")
    for rank, (idx, dist) in enumerate(zip(flat_indices, flat_distances), 1):
        neighbor_track = df.iloc[idx]
        match_percentage = (1 / (1 + dist)) * 100
        
        print(f"{rank}. '{neighbor_track['track_name']}' by {neighbor_track['artists']}")
        print(f"   [Score: {match_percentage:.1f}% Match] -> Danceability: {neighbor_track['danceability']:.2f}, Tempo: {neighbor_track['tempo']:.1f}")

if __name__ == "__main__":
    # Prevent crash if executed standalone without main.py control variables
    print("⚠️ This evaluation file must be executed via the central main.py driver script.")
