import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

def smiles_to_fp(smiles):
    """
    Converts a SMILES string into a 2048-bit Morgan Fingerprint.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        return np.array(fp)
    return None

def prepare_features(data_path="data/chembl_drugs.csv"):
    """
    Loads data and generates the feature matrix (X) and labels (y).
    """
    df = pd.read_csv(data_path)
    print("Generating molecular fingerprints...")
    df['fingerprint'] = df['smiles'].apply(smiles_to_fp)
    df = df.dropna(subset=['fingerprint'])
    
    X = np.stack(df['fingerprint'].values)
    y = df['atc_level1'].values
    return X, y