import shap
import joblib
import matplotlib.pyplot as plt
import os
from features import prepare_features
from sklearn.model_selection import train_test_split

def generate_shap_plot():
    """
    Generates and saves the SHAP summary plot for the best model.
    """
    if not os.path.exists("data/best_model.pkl"):
        print("Error: data/best_model.pkl not found. Please run train.py first.")
        return

    X, y = prepare_features()
    model = joblib.load('data/best_model.pkl')
    le = joblib.load('data/label_encoder.pkl')
    
    y_encoded = le.transform(y)
    _, X_test, _, _ = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    print("Calculating SHAP values (this might take a minute)...")
    explainer = shap.TreeExplainer(model)
    explanation = explainer(X_test, check_additivity=False)
    
    # Extract class 0
    shap_values_class_0 = explanation[:, :, 0]
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_class_0.values, X_test, plot_type="bar", show=False)
    plt.title(f"Top Features Influencing ATC Class 0 ({le.classes_[0]}) Prediction")
    plt.tight_layout()
    
    os.makedirs('data', exist_ok=True)
    plt.savefig("data/shap_summary.png", dpi=300)
    print("SHAP plot saved to data/shap_summary.png")
    plt.show()

if __name__ == "__main__":
    generate_shap_plot()