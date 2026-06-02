from src.data_preprocessing import preprocess_data
from src.train_model import train_model
from src.evaluate import evaluate_model

def main():
    # Hardcoded source folder path according to your project standard layout
    data_path = r"C:\Users\hp\Project work\Content recommendation system\data\raw\dataset.csv"
    
    # Run pipeline stages sequentially by passing data variables in-memory
    df = preprocess_data(data_path)
    model, X_scaled, metadata_df = train_model(df)
    evaluate_model(model, X_scaled, metadata_df)

if __name__ == "__main__":
    main()
