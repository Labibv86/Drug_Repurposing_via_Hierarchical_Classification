import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_eda():
    """
    Generates and saves the class distribution plot.
    """
    data_path = "data/chembl_drugs.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run fetch_data.py first.")
        return

    df = pd.read_csv(data_path)
    print("Generating EDA Plot...")
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 6))
    
    # Plot top 15 classes
    top_classes = df['atc_level1'].value_counts().index[:15]
    sns.countplot(data=df, y='atc_level1', order=top_classes, palette='viridis')
    
    plt.title('Top 15 ATC Level 1 Class Distributions', fontsize=14)
    plt.xlabel('Number of Drugs', fontsize=12)
    plt.ylabel('ATC Level 1 Class', fontsize=12)
    plt.tight_layout()
    
    os.makedirs('data', exist_ok=True)
    plt.savefig('data/eda_class_distribution.png', dpi=300)
    print("Saved class distribution plot to data/eda_class_distribution.png")
    plt.show()

if __name__ == "__main__":
    generate_eda()