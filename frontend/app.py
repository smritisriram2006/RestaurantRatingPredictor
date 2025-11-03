# frontend/app.py

import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(layout="wide")
st.title("Restaurant Rating Predictor")

# --- Robust Path Construction ---
try:
    # Get the absolute path of the directory where this script (app.py) is located
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    # Get the project root directory by going one level up from the app's directory
    PROJECT_ROOT = os.path.dirname(APP_DIR)
    
    # Join the project root with just the folder name 'models'
    MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

    # Join the model directory with just the file names
    MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_no_votes.pkl")
    SCALER_PATH = os.path.join(MODEL_DIR, "random_forest_no_votes_scaler.pkl")
    COLUMNS_PATH = os.path.join(MODEL_DIR, "random_forest_no_votes_columns.pkl")

    # --- Artifact Loading ---
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    model_columns = joblib.load(COLUMNS_PATH)

    st.success(f"✅ Model artifacts loaded successfully. Model expects {len(model_columns)} features.")

except Exception as e:
    st.error(f"❌ CRITICAL ERROR: Could not load model files.")
    st.error(f"Error: {e}")
    st.error(f"Please ensure the 'models' folder exists in your project root and contains the '.pkl' files.")
    st.stop()


# --- User Inputs ---
st.header("Restaurant Features")
longitude = st.number_input("Longitude", value=78.00, format="%.4f")
latitude = st.number_input("Latitude", value=27.00, format="%.4f")
avg_cost = st.number_input("Average Cost for Two", min_value=0, value=500)
price_range = st.slider("Price Range (1-4)", 1, 4, 2)
has_online_delivery = st.selectbox("Has Online Delivery?", ["No", "Yes"])
has_table_booking = st.selectbox("Has Table Booking?", ["No", "Yes"])


if st.button("Predict Rating", type="primary"):
    # 1. Create initial DataFrame from user input
    input_df = pd.DataFrame({
        "Longitude": [longitude], "Latitude": [latitude],
        "Average Cost for two": [avg_cost], "Price range": [price_range],
        "Has Online delivery": [1 if has_online_delivery == "Yes" else 0],
        "Has Table booking": [1 if has_table_booking == "Yes" else 0],
    })

    # 2. Reindex the DataFrame to match the training columns
    X_new_reindexed = input_df.reindex(columns=model_columns, fill_value=0)
    
    # 3. Scale the numeric features
    X_new_scaled = X_new_reindexed.copy()
    numeric_cols = ['Longitude','Latitude','Average Cost for two','Price range']
    X_new_scaled[numeric_cols] = scaler.transform(X_new_scaled[numeric_cols])
    
    # 4. Prediction
    prediction = model.predict(X_new_scaled)[0]
    
    st.header("Prediction Result")
    st.success(f"Predicted Aggregate Rating: {prediction:.2f}")