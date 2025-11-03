# train_model.py

import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def train_and_evaluate(X_train, X_test, y_train, y_test, scaler=None, model_path="models/random_forest_model.pkl"):
    """
    Trains a model, evaluates it, and saves the model, scaler, and training columns.
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Train model
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MSE: {mse:.3f}")
    print(f"R²: {r2:.3f}")
    
    # --- Save Artifacts ---
    
    # Save model
    joblib.dump(model, model_path)
    print(f"✅ Model saved: {model_path}")
    
    # Save scaler
    if scaler:
        scaler_path = model_path.replace(".pkl", "_scaler.pkl")
        joblib.dump(scaler, scaler_path)
        print(f"✅ Scaler saved: {scaler_path}")

    # --- ADD THIS SECTION TO SAVE THE TRAINING COLUMNS ---
    # This is the "contract" the model expects for future predictions.
    columns_path = model_path.replace(".pkl", "_columns.pkl")
    joblib.dump(X_train.columns, columns_path)
    print(f"✅ Training columns saved: {columns_path}")
    # --------------------------------------------------------
    
    # Save metrics
    with open("results/metrics.txt", "w") as f:
        f.write(f"MSE: {mse:.3f}\nR²: {r2:.3f}")
    print("✅ Metrics saved: results/metrics.txt")
    
    return model