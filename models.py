import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool as gap
from scipy.stats import pearsonr, spearmanr
from lifelines.utils import concordance_index
from sklearn.metrics import mean_squared_error

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _get_activation_fn(name: str):
    if name == 'relu': return nn.ReLU
    elif name == 'silu': return nn.SiLU
    elif name == 'gelu': return nn.GELU
    else: raise ValueError(f"Unsupported activation function: {name}")

# Global Scaffolds Embedding
class EnhancedMolecularGATExtractor(nn.Module):
    def __init__(self, num_features_xd, gat_v1_out_channels, gat_v1_heads, output_dim, dropout, activation_fn):
        super(EnhancedMolecularGATExtractor, self).__init__()
        self.gat1 = GATConv(num_features_xd, gat_v1_out_channels, heads=gat_v1_heads, dropout=dropout)
        self.gat2 = GATConv(gat_v1_out_channels * gat_v1_heads, output_dim, heads=1, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(gat_v1_out_channels * gat_v1_heads)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.res_proj1 = nn.Linear(num_features_xd, gat_v1_out_channels * gat_v1_heads)
        self.res_proj2 = nn.Linear(gat_v1_out_channels * gat_v1_heads, output_dim)
        self.relu = activation_fn()
        self.dropout = nn.Dropout(dropout)
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        residual1 = self.res_proj1(x)
        x = self.gat1(x, edge_index)
        x = self.bn1(x); x = F.elu(x); x = x + residual1
        residual2 = self.res_proj2(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        x = self.bn2(x); x = self.relu(x); x = x + residual2
        x = gap(x, batch)
        return x

class DrugFeatureFusion(nn.Module):
    def __init__(self, espf_dim, jaccard_dim, fusion_dim, n_heads, dropout, activation_fn):
        super(DrugFeatureFusion, self).__init__()
        self.jaccard_projector = nn.Sequential(
            nn.Linear(jaccard_dim, fusion_dim),
            activation_fn(),
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout)
        )
        self.gat_projector = nn.Sequential(
            nn.Linear(256, fusion_dim),
            activation_fn(),
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout)
        )
        self.espf_projector = ESPFMLPProjector(input_dim=espf_dim, output_dim=fusion_dim, dropout_rate=dropout, activation_fn=activation_fn)
        self.chem_fusion = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            activation_fn(),
            nn.LayerNorm(fusion_dim)
        )
        self.attention = MultiHeadAttention(input_dim=fusion_dim, n_heads=n_heads)

    def forward(self, espf, jaccard, gat):
        jaccard_token = self.jaccard_projector(jaccard)
        gat_token = self.gat_projector(gat)
        
        combined_chem_features = torch.cat([jaccard_token, gat_token], dim=1)
        fused_chem_token = self.chem_fusion(combined_chem_features)
        
        espf_token = self.espf_projector(espf)
        
        feature_stack = torch.stack([fused_chem_token, espf_token], dim=1)
        attended_features = self.attention(feature_stack)
        fused_vector = torch.mean(attended_features, dim=1)
        return fused_vector

class DrugResponsePredictor(nn.Module):
    def __init__(self, args, atom_feature_dim, cell_feature_dim, espf_dim, jaccard_dim):
        super(DrugResponsePredictor, self).__init__()
        activation_class = _get_activation_fn(args.activation)
        self.gat_extractor = EnhancedMolecularGATExtractor(
            num_features_xd=atom_feature_dim, gat_v1_out_channels=args.gat_v1_out_channels, 
            gat_v1_heads=args.gat_v1_heads, output_dim=256, dropout=args.dropout, 
            activation_fn=activation_class
        )
        fusion_dim = 256
        self.drug_fusion = DrugFeatureFusion(
            espf_dim=espf_dim, jaccard_dim=jaccard_dim, fusion_dim=fusion_dim, 
            n_heads=args.n_heads, dropout=args.dropout, activation_fn=activation_class
        )
        predictor_input_dim = fusion_dim * 2 + cell_feature_dim
        self.predictor = Predictor(
            predictor_input_dim, args.hidden_dim, dropout_rate=args.dropout, 
            activation_fn=activation_class
        )
    def forward(self, data):
        for key in data:
            if hasattr(data[key], 'to'): data[key] = data[key].to(device)
        gat1 = self.gat_extractor(data['d1_graph'])
        gat2 = self.gat_extractor(data['d2_graph'])
        fused_d1 = self.drug_fusion(data['d1_espf'], data['d1_jaccard'], gat1)
        fused_d2 = self.drug_fusion(data['d2_espf'], data['d2_jaccard'], gat2)
        final_vec = torch.cat([fused_d1, fused_d2, data['cell']], dim=1)
        return self.predictor(final_vec)

class ESPFMLPProjector(nn.Module):
    def __init__(self, input_dim, output_dim, dropout_rate, activation_fn):
        super(ESPFMLPProjector, self).__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim), 
            activation_fn(), 
            nn.LayerNorm(output_dim), 
            nn.Dropout(dropout_rate)
        )
    def forward(self, espf_features):
        return self.projection(espf_features)

class ResBlock(nn.Module):
    def __init__(self, size: int, dropout_rate: float, activation_fn):
        super(ResBlock, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(size, size), nn.BatchNorm1d(size), activation_fn(), 
            nn.Dropout(dropout_rate), 
            nn.Linear(size, size), nn.BatchNorm1d(size)
        )
        self.activation = activation_fn()
    def forward(self, x):
        return self.activation(self.layers(x) + x)

class Predictor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout_rate, activation_fn):
        super(Predictor, self).__init__()
        self.initial_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size), 
            nn.BatchNorm1d(hidden_size), 
            activation_fn()
        )
        self.res_blocks = nn.Sequential(
            ResBlock(hidden_size, dropout_rate, activation_fn), 
            ResBlock(hidden_size, dropout_rate, activation_fn)
        )
        self.final_layer = nn.Linear(hidden_size, 1)
    def forward(self, feat):
        x = self.initial_projection(feat)
        x = self.res_blocks(x)
        return self.final_layer(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, n_heads):
        super(MultiHeadAttention, self).__init__()
        assert input_dim % n_heads == 0
        self.d_k = self.d_v = input_dim // n_heads
        self.n_heads = n_heads
        self.W_Q = nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_K = nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_V = nn.Linear(input_dim, self.d_v * self.n_heads, bias=False)
        self.fc = nn.Linear(self.n_heads * self.d_v, input_dim, bias=False)
        self.layer_norm = nn.LayerNorm(input_dim)
    def forward(self, x):
        residual, batch_size = x, x.size(0)
        q = self.W_Q(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2)
        k = self.W_K(x).view(batch_size, -1, self.n_heads, self.d_k).transpose(1,2)
        v = self.W_V(x).view(batch_size, -1, self.n_heads, self.d_v).transpose(1,2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / np.sqrt(self.d_k)
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, v).transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v)
        output = self.fc(context)
        return self.layer_norm(output + residual)

class MAFSyn:
    def __init__(self, modeldir, foldnum, args, atom_feature_dim, cell_feature_dim, espf_dim, jaccard_dim):
        self.args = args
        self.model = DrugResponsePredictor(args, atom_feature_dim, cell_feature_dim, espf_dim, jaccard_dim).to(device)
        self.modeldir = modeldir
        self.fold = foldnum

    def train(self, train_loader, val_loader):
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        loss_fn = nn.MSELoss()
        
        scaler = torch.amp.GradScaler('cuda', enabled=self.args.use_amp)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.args.epochs, eta_min=1e-7)

        best_mse = float('inf')
        best_epoch = 0
        patience_counter = 0

        for epo in range(self.args.epochs):
            self.model.train()
            for batch in train_loader:
                opt.zero_grad()
                labels = batch['label'].to(device)
                
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16, enabled=self.args.use_amp):
                    scores = self.model(batch).squeeze(1)
                    loss = loss_fn(scores, labels)

                scaler.scale(loss).backward()

                if self.args.max_grad_norm > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.args.max_grad_norm)

                scaler.step(opt)
                scaler.update()

            scheduler.step()

            val_rmse, _, _, _ = self.predict(val_loader)
            val_mse = val_rmse ** 2
            
            print(f"\rEpoch {epo+1}/{self.args.epochs} - Val MSE: {val_mse:.4f}", end="")
            
            if val_mse < best_mse:
                best_mse = val_mse
                best_epoch = epo + 1
                patience_counter = 0
                self.save_model()
            else:
                patience_counter += 1

            if patience_counter >= self.args.patience:
                print(f"\nEarly stopping triggered after {self.args.patience} epochs with no improvement.")
                break
        
        print(f"\nLoading best model from epoch {best_epoch} with Val MSE: {best_mse:.4f}")
        self.model.load_state_dict(torch.load(os.path.join(self.modeldir, 'model.pt')))
        return best_epoch

    def predict(self, data_loader):
        self.model.eval()
        y_label, y_pred = [], []
        with torch.no_grad():
            for batch in data_loader:
                labels = batch['label'].numpy()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16, enabled=self.args.use_amp):
                    scores = self.model(batch).squeeze(1).cpu().numpy()
                y_label.extend(labels.flatten().tolist())
                y_pred.extend(scores.flatten().tolist())
        
        y_label, y_pred = np.array(y_label), np.array(y_pred)
        if len(y_label) < 2: return np.nan, np.nan, np.nan, np.nan

        rmse = np.sqrt(mean_squared_error(y_label, y_pred))
        pearson_corr = pearsonr(y_label, y_pred)[0]
        spearman_corr = spearmanr(y_label, y_pred)[0]
        ci = concordance_index(y_label, y_pred)
        return rmse, pearson_corr, spearman_corr, ci

    def save_model(self):
        torch.save(self.model.state_dict(), os.path.join(self.modeldir, 'model.pt'))
