# feature_analysis.py

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

def plot_feature_importance(model_path, feature_names, top_n=20):
    model = joblib.load(model_path)
    
    if not hasattr(model, "feature_importances_"):
        print("❌ Model does not have feature_importances_ attribute.")
        return
    
    importances = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False).head(top_n)
    
    plt.figure(figsize=(10,6))
    plt.barh(importances['Feature'][::-1], importances['Importance'][::-1], color='skyblue')
    plt.title(f"Top {top_n} Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/feature_importance.png")
    plt.show()
    
    print("✅ Feature importance plot saved: results/feature_importance.png")
    print(importances)
