# main.py

from src.data_preprocessing import preprocess_data
from src.train_model import train_and_evaluate
from src.feature_analysis import plot_feature_importance

if __name__ == "__main__":
    data_path = r"C:\Users\91994\Documents\restaurant_rating_predictor\data\Dataset .csv"
    
    # Preprocess without Votes (focus on intrinsic features)
    X_train, X_test, y_train, y_test, scaler = preprocess_data(data_path, drop_votes=True)
    
    # Train Random Forest
    model = train_and_evaluate(X_train, X_test, y_train, y_test, scaler, model_path="models/random_forest_no_votes.pkl")
    
    # Plot feature importance
    plot_feature_importance("models/random_forest_no_votes.pkl", X_train.columns, top_n=20)
