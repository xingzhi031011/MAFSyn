import os
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch.utils import data
from torch_geometric.data import Data
from torch_geometric.data.batch import Batch
from subword_nmt.apply_bpe import BPE
import codecs
from sklearn.decomposition import PCA

# Functional Embedding
class ESPFEncoder:
    def __init__(self, vocab_path, subword_map_path):
        bpe_codes_drug = codecs.open(vocab_path)
        self.dbpe = BPE(bpe_codes_drug, merges=-1, separator='')
        sub_csv = pd.read_csv(subword_map_path)
        self.idx2word_d = sub_csv['index'].values
        self.word2idx_d = dict(zip(self.idx2word_d, range(0, len(self.idx2word_d))))

    def smiles_to_espf(self, smiles):
        t1 = self.dbpe.process_line(smiles).split()
        try:
            i1 = np.asarray([self.word2idx_d[i] for i in t1])
        except KeyError:
            i1 = np.array([0])
        v1 = np.zeros(len(self.idx2word_d))
        v1[i1] = 1
        return v1

# Local Structural Embedding
class MolecularFeatureExtractor:
    def __init__(self, radius=2, nBits=1024):
        self.radius = radius
        self.nBits = nBits
        self.ATOM_FEAT_DIM = self.get_atom_feature_dim()

    def get_atom_feature_dim(self):
        return 57

    def _smiles_to_morgan(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(self.nBits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.radius, self.nBits)
        return np.array(fp, dtype=np.float32)

    def _smiles_to_graph(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        atom_features = np.array([self._atom_features(atom) for atom in mol.GetAtoms()], dtype=np.float32)
        edges = []
        for bond in mol.GetBonds():
            edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        if not edges:
            edge_index = np.empty((2, 0), dtype=np.int64)
        else:
            edge_index = np.array(edges, dtype=np.int64).T
        return Data(x=torch.tensor(atom_features), edge_index=torch.tensor(edge_index))

    def _atom_features(self, atom):
        feature_vec = np.zeros(self.ATOM_FEAT_DIM)
        symbol_list = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr']
        try:
            loc = symbol_list.index(atom.GetSymbol())
            feature_vec[loc] = 1
        except ValueError:
            pass
        offset = len(symbol_list)
        degree = atom.GetDegree()
        if degree < 6:
            feature_vec[offset + degree] = 1
        offset += 6
        hybridization_map = {
            Chem.rdchem.HybridizationType.SP: 0, Chem.rdchem.HybridizationType.SP2: 1,
            Chem.rdchem.HybridizationType.SP3: 2, Chem.rdchem.HybridizationType.SP3D: 3,
            Chem.rdchem.HybridizationType.SP3D2: 4,
        }
        hybridization = atom.GetHybridization()
        if hybridization in hybridization_map:
            feature_vec[offset + hybridization_map[hybridization]] = 1
        offset += 5
        num_hs = atom.GetTotalNumHs()
        if num_hs < 5:
            feature_vec[offset + num_hs] = 1
        offset += 5
        if atom.IsInRing():
            feature_vec[offset] = 1
        offset += 1
        if atom.GetIsAromatic():
            feature_vec[offset] = 1
        return feature_vec

    def extract_features(self, smiles):
        morgan = self._smiles_to_morgan(smiles)
        graph = self._smiles_to_graph(smiles)
        if graph is None:
            graph = Data(x=torch.zeros(1, self.ATOM_FEAT_DIM), edge_index=torch.zeros((2, 0), dtype=torch.long))
        return {'morgan': morgan, 'graph': graph}

class GetData:
    def __init__(self, data_path, folds, espf_vocab_path, espf_subword_map_path, jaccard_pca_dim):
        self.data_path = data_path
        self.folds = folds
        self.jaccard_pca_dim = jaccard_pca_dim
        self.drugsmilefile = os.path.join(data_path, 'smiles.csv')
        self.cinfofile = os.path.join(data_path, 'cell2id.tsv')
        self.cfeaturefile = os.path.join(data_path, 'oneil_cellline_feat.npy')
        self.datasetfile = os.path.join(data_path, 'synergyloewe.txt')
        self.drug_features = {}
        self.cell_features = {}
        self.feature_extractor = MolecularFeatureExtractor()
        self.espf_encoder = ESPFEncoder(vocab_path=espf_vocab_path, subword_map_path=espf_subword_map_path)
        self.espf_dim = None
        self.jaccard_dim = None

    def _prepare_jaccard_pca_features(self, df_smiles):
        # Autoencoder Compression
        print(f"--- Preparing Jaccard similarity + PCA features... ---")
        anchor_drugs = sorted(list(df_smiles['name'].unique()))
        num_unique_drugs = len(anchor_drugs)
        
        morgan_matrix = np.array([self.drug_features[name]['morgan'] for name in anchor_drugs])
        
        intersection = morgan_matrix @ morgan_matrix.T
        fp_sums = morgan_matrix.sum(axis=1)
        sum_matrix = fp_sums[:, np.newaxis] + fp_sums[np.newaxis, :]
        union = sum_matrix - intersection
        jaccard_sim_matrix = intersection / (union + 1e-8)
        
        effective_pca_dim = min(self.jaccard_pca_dim, num_unique_drugs)
        if self.jaccard_pca_dim > num_unique_drugs:
            print(f"WARNING: Requested jaccard_pca_dim ({self.jaccard_pca_dim}) > num unique drugs ({num_unique_drugs}). Capping to {effective_pca_dim}.")

        pca = PCA(n_components=effective_pca_dim)
        jaccard_pca_vectors = pca.fit_transform(jaccard_sim_matrix)

        self.jaccard_dim = effective_pca_dim

        for i, drug_name in enumerate(anchor_drugs):
            self.drug_features[drug_name]['jaccard'] = jaccard_pca_vectors[i].astype(np.float32)

    def prepare_features(self):
        print("--- Preparing features... ---")
        df_smiles = pd.read_csv(self.drugsmilefile)
        
        sample_smiles = df_smiles.iloc[0]['smile']
        sample_espf_vec = self.espf_encoder.smiles_to_espf(sample_smiles)
        self.espf_dim = sample_espf_vec.shape[0]

        for _, row in df_smiles.iterrows():
            drug_name, smiles = row['name'], row['smile']
            mol_features = self.feature_extractor.extract_features(smiles)
            espf_vec = self.espf_encoder.smiles_to_espf(smiles).astype(np.float32)
            self.drug_features[drug_name] = {
                'morgan': mol_features['morgan'],
                'graph': mol_features['graph'],
                'espf': espf_vec
            }
        
        self._prepare_jaccard_pca_features(df_smiles)

        df_cell_info = pd.read_csv(self.cinfofile, sep='\t', header=0)
        cell_raw_features = np.load(self.cfeaturefile)
        for i, cell_name in enumerate(df_cell_info['cell']):
            self.cell_features[cell_name] = np.array(cell_raw_features[i], dtype=np.float32)
        print("--- Feature preparation complete. ---")
        return self.drug_features, self.cell_features

    def get_dataset(self):
        original_df = pd.read_csv(self.datasetfile, sep='\t')
        augmented_data = []
        for _, row in original_df.iterrows():
            augmented_data.append(row.to_dict())
            swapped_row = row.copy()
            swapped_row['drugname1'], swapped_row['drugname2'] = row['drugname2'], row['drugname1']
            augmented_data.append(swapped_row.to_dict())
        augmented_df = pd.DataFrame(augmented_data)
        return augmented_df

    def split_data(self, dataset, fold_num):
        train_data = dataset[dataset['fold'] != fold_num].reset_index(drop=True)
        test_data = dataset[dataset['fold'] == fold_num].reset_index(drop=True)
        return train_data, test_data

class data_process_loader(data.Dataset):
    def __init__(self, df, drug_features, cell_features):
        self.df = df
        self.drug_features = drug_features
        self.cell_features = cell_features

    def __len__(self): return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        d1_features = self.drug_features[row['drugname1']]
        d2_features = self.drug_features[row['drugname2']]
        cell_vec = self.cell_features[row['cell_line']]
        return {
            'd1_jaccard': d1_features['jaccard'], 'd2_jaccard': d2_features['jaccard'],
            'd1_graph': d1_features['graph'], 'd2_graph': d2_features['graph'],
            'd1_espf': d1_features['espf'], 'd2_espf': d2_features['espf'],
            'cell': cell_vec, 'label': float(row['synergy']), 'cell_line': row['cell_line']
        }

def collate_fn(batch):
    for i in range(len(batch)):
        for key in ['d1_jaccard', 'd2_jaccard', 'd1_espf', 'd2_espf', 'cell', 'label']:
            if key in batch[i] and not isinstance(batch[i][key], torch.Tensor):
                batch[i][key] = torch.from_numpy(np.array(batch[i][key])) if key != 'label' else torch.tensor(batch[i][key])
    d1_graphs = Batch.from_data_list([d['d1_graph'] for d in batch])
    d2_graphs = Batch.from_data_list([d['d2_graph'] for d in batch])
    collated_batch = {
        'd1_jaccard': torch.stack([d['d1_jaccard'] for d in batch]),
        'd2_jaccard': torch.stack([d['d2_jaccard'] for d in batch]),
        'd1_graph': d1_graphs, 'd2_graph': d2_graphs,
        'd1_espf': torch.stack([d['d1_espf'] for d in batch]),
        'd2_espf': torch.stack([d['d2_espf'] for d in batch]),
        'cell': torch.stack([d['cell'] for d in batch]),
        'label': torch.stack([d['label'] for d in batch]).float(),
        'cell_line': [d['cell_line'] for d in batch]
    }
    return collated_batch
