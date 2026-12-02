import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from features import prepare_features

def train_models():
    """
    Trains 5 ML models, saves the best one, and generates a comparison bar chart.
    """
    if not os.path.exists("data/chembl_drugs.csv"):
        print("Error: data/chembl_drugs.csv not found. Please run fetch_data.py first.")
        return

    X, y = prepare_features()
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric='mlogloss', random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, n_jobs=-1),
        "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42),
        "SVM (Linear)": SVC(kernel='linear', class_weight='balanced', random_state=42)
    }

    results = []
    best_model = None
    best_acc = 0

    print("\nTraining models...")
    for name, model in models.items():
        print(f"  -> Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        f1_macro = f1_score(y_test, preds, average='macro')
        f1_weighted = f1_score(y_test, preds, average='weighted')
        
        results.append({"Model": name, "Accuracy": acc, "Macro F1": f1_macro, "Weighted F1": f1_weighted})
        
        if acc > best_acc:
            best_acc = acc
            best_model = model

    # Print Results
    results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    print("\n=== FINAL RESULTS ===")
    print(results_df.to_string(index=False))

    # Save Best Model
    joblib.dump(best_model, 'data/best_model.pkl')
    joblib.dump(le, 'data/label_encoder.pkl')
    print(f"\nSaved best model ({best_model.__class__.__name__}) to data/")

    # Generate Model Comparison Plot
    print("\nGenerating Model Comparison Plot...")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=results_df, x='Accuracy', y='Model', palette='magma')
    
    for i, v in enumerate(results_df['Accuracy']):
        ax.text(v + 0.005, i, f"{v:.4f}", va='center', fontweight='bold', fontsize=11)

    plt.title('Model Comparison: Accuracy on ATC Level 1 Classification', fontsize=14)
    plt.xlabel('Accuracy Score', fontsize=12)
    plt.ylabel('Machine Learning Model', fontsize=12)
    plt.xlim(0, 0.65)
    plt.tight_layout()
    plt.savefig('data/model_comparison.png', dpi=300)
    print("Saved model comparison chart to data/model_comparison.png")
    plt.show()

if __name__ == "__main__":
    train_models()