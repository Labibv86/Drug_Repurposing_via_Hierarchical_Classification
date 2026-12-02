import pandas as pd
from chembl_webresource_client.new_client import new_client
import os

def fetch_chembl_data(save_path="data/chembl_drugs.csv"):
    """
    Fetches small molecule drugs with ATC codes and SMILES from ChEMBL.
    """
    print("Fetching FULL data from ChEMBL... (this may take a minute)")
    molecule = new_client.molecule
    mols = molecule.filter(molecule_type='Small molecule', atc_classifications__isnull=False).only(
        ['molecule_chembl_id', 'pref_name', 'molecule_structures', 'atc_classifications']
    )

    data = []
    for m in mols:
        if m.get('molecule_structures') and m['molecule_structures'].get('canonical_smiles'):
            atc = m['atc_classifications'][0]
            data.append({
                'chembl_id': m['molecule_chembl_id'],
                'name': m['pref_name'],
                'smiles': m['molecule_structures']['canonical_smiles'],
                'atc_code': atc
            })

    df = pd.DataFrame(data)
    
    # Extract Level 1 ATC code (first letter)
    df['atc_level1'] = df['atc_code'].str[0]

    # Drop classes with less than 5 samples
    class_counts = df['atc_level1'].value_counts()
    valid_classes = class_counts[class_counts >= 5].index
    df = df[df['atc_level1'].isin(valid_classes)]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Saved {len(df)} records to {save_path} with {df['atc_level1'].nunique()} classes.")

if __name__ == "__main__":
    fetch_chembl_data()