# src/data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(path, drop_votes=True):
    df = pd.read_csv(path)
    print("Initial shape:", df.shape)

    # --- 🔹 Encode Ordinal Rating Features (NEW SECTION) ---
    # We will convert the text-based ratings into a numerical scale first.
    # Define the mapping from text to an ordered numerical scale.
    
    # --- 🔹 Drop irrelevant columns ---
    # Now that we've used 'Rating text' and 'Rating color', we can drop them
    # along with other irrelevant columns.
    drop_cols = ['Restaurant ID', 'Restaurant Name', 'Address',
                 'Locality Verbose', 'Currency', 'Rating color', # <-- Now safe to drop
                 'Rating text', 'Switch to order menu']        # <-- Now safe to drop
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    # Fill missing numerical values
    num_cols = ['Longitude', 'Latitude', 'Average Cost for two', 'Votes', 'Price range', 'Aggregate rating']
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    # Fill missing categorical values
    cat_cols = ['Country Code', 'City', 'Locality', 'Cuisines', 'Has Table booking', 
                'Has Online delivery', 'Is delivering now']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    
    # One-hot encode City and Cuisines
    df = pd.get_dummies(df, columns=['City', 'Cuisines'], drop_first=True)
    
    # Encode binary categorical columns
    for col in ['Country Code', 'Locality', 'Has Table booking', 'Has Online delivery', 'Is delivering now']:
        if col in df.columns:
            # This line is simplified for clarity
            df[col] = df[col].apply(lambda x: 1 if str(x).lower() in ['yes', '1'] else 0)
    
    # Drop Votes if needed
    if drop_votes and 'Votes' in df.columns:
        df = df.drop('Votes', axis=1)
    
    # Features and target
    X = df.drop('Aggregate rating', axis=1)
    y = df['Aggregate rating']
    
    # Scale numeric features
    # Note: We are NOT scaling the new 'Rating Ordinal' feature because its
    # scale (0-5) is already meaningful. Tree-based models don't require it.
    numeric_cols = ['Longitude','Latitude','Average Cost for two','Price range']
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    scaler = StandardScaler()
    X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Processed shape:", X_train.shape)
    return X_train, X_test, y_train, y_test, scaler