"""
Banknote Authentication - Prediction Script
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

def predict_banknote(features):
    """
    Predict if a banknote is genuine or fake
    
    Parameters:
    -----------
    features : array-like, shape (4,)
        [variance, skewness, curtosis, entropy]
    
    Returns:
    --------
    prediction : int
        0 for genuine, 1 for fake
    """
    # Load model
    model = joblib.load('models/lbp_random_forest.pkl')
    
    # Reshape features
    features = np.array(features).reshape(1, -1)
    
    # Predict
    prediction = model.predict(features)
    probability = model.predict_proba(features)
    
    return prediction[0], probability[0]


if __name__ == "__main__":
    # Example usage
    test_features = [3.6216, 8.6661, -2.8073, -0.44699]
    pred, prob = predict_banknote(test_features)
    
    label = "Sahte" if pred == 1 else "Gerçek"
    confidence = max(prob) * 100
    
    print(f"Tahmin: {label}")
    print(f"Güven: {confidence:.2f}%")
