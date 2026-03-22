import os
import argparse
import numpy as np
import time
from torch.utils.data import DataLoader
from data_utils import GetData, data_process_loader, collate_fn
from models import MAFSyn

def parse_args():
    parser = argparse.ArgumentParser(description='Drug Response Prediction Model - v3.3.final (Optimized Hybrid)')
    parser.add_argument('--lr', type=float, default=4.202746031627377e-05)
    parser.add_argument('--dropout', type=float, default=0.29661548454713726)
    parser.add_argument('--hidden_dim', type=int, default=2048)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--gat_v1_out_channels', type=int, default=64)
    parser.add_argument('--gat_v1_heads', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=37)
    parser.add_argument('--activation', type=str, default='silu', choices=['relu', 'silu', 'gelu'])
    parser.add_argument('--weight_decay', type=float, default=1.0611635694630308e-06)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--use_amp', action='store_true')
    parser.add_argument('--data_path', type=str, default='data')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--model_dir', type=str, default='models_output_v3.3_final_optimized_hybrid')
    parser.add_argument('--espf_vocab_path', type=str, default='data/codes_drug_chembl_1500.txt')
    parser.add_argument('--espf_subword_map_path', type=str, default='data/subword_units_map_drug_chembl_1500.csv')
    return parser.parse_args()

def main():
    start_time = time.time()
    args = parse_args()

    print("\n--- Key Training Settings ---")
    print(f"Using Optimized Hybrid Model (v3.3.final)")
    print(f"Using Automatic Mixed Precision: {args.use_amp}")
    print(f"Fixed Jaccard PCA Dimension: 38")
    print("-----------------------------\n")

    data_handler = GetData(data_path=args.data_path, folds=args.folds,
                           espf_vocab_path=args.espf_vocab_path, 
                           espf_subword_map_path=args.espf_subword_map_path,
                           jaccard_pca_dim=38)
    
    drug_features, cell_features = data_handler.prepare_features()
    full_dataset = data_handler.get_dataset()
    atom_feature_dim = data_handler.feature_extractor.ATOM_FEAT_DIM
    cell_feature_dim = next(iter(cell_features.values())).shape[0]
    espf_dim = data_handler.espf_dim
    jaccard_dim = data_handler.jaccard_dim
    
    print("\n--- Feature Dimensions ---")
    print(f"Atom feature dimension: {atom_feature_dim}")
    print(f"Cell feature dimension: {cell_feature_dim}")
    print(f"ESPF feature dimension: {espf_dim}")
    print(f"Final Jaccard-PCA embedding dimension: {jaccard_dim}")
    print("--------------------------\n")
    
    results = []
    convergence_epochs = []
    
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
        
    for fn in range(args.folds):
        print(f"===== FOLD {fn+1}/{args.folds} =====")
        train_df, test_df = data_handler.split_data(full_dataset, fold_num=fn)
        train_dataset = data_process_loader(train_df, drug_features, cell_features)
        test_dataset = data_process_loader(test_df, drug_features, cell_features)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
        val_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
        fold_model_dir = os.path.join(args.model_dir, f'fold_{fn}')
        if not os.path.exists(fold_model_dir): os.makedirs(fold_model_dir)
        
        model_trainer = MAFSyn(modeldir=fold_model_dir, foldnum=fn, args=args,
                               atom_feature_dim=atom_feature_dim, cell_feature_dim=cell_feature_dim,
                               espf_dim=espf_dim, jaccard_dim=jaccard_dim)
        
        best_epoch = model_trainer.train(train_loader, val_loader)
        convergence_epochs.append(best_epoch)

        print("\n--- Final Evaluation on Test Set ---")
        rmse, pearson, spearman, ci = model_trainer.predict(val_loader)
        mse = rmse**2
        results.append([rmse, mse, pearson, spearman, ci])
        print(f"Fold {fn+1} Results -> RMSE: {rmse:.4f}, MSE: {mse:.4f}, Pearson: {pearson:.4f}, Spearman: {spearman:.4f}, CI: {ci:.4f}")

    results_arr = np.array(results)
    avg_results = np.nanmean(results_arr, axis=0)
    std_results = np.nanstd(results_arr, axis=0)
    avg_convergence_epoch = np.mean(convergence_epochs)
    
    print("\n===== Cross-Validation Average Results =====")
    print(f"RMSE_AVG: {avg_results[0]:.4f}, MSE_AVG: {avg_results[1]:.4f}, Pearson_AVG: {avg_results[2]:.4f}, Spearman_AVG: {avg_results[3]:.4f}, CI_AVG: {avg_results[4]:.4f}")
    
    print("\n===== Additional Statistics =====")
    print(f"Standard Deviations -> RMSE_STD: {std_results[0]:.4f}, MSE_STD: {std_results[1]:.4f}, Pearson_STD: {std_results[2]:.4f}, Spearman_STD: {std_results[3]:.4f}, CI_STD: {std_results[4]:.4f}")
    print(f"Average Convergence Epoch: {avg_convergence_epoch:.2f}")

    end_time = time.time()
    total_duration = end_time - start_time
    hours, rem = divmod(total_duration, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Total Execution Time: {int(hours):02}:{int(minutes):02}:{seconds:05.2f}")

if __name__ == '__main__':
    main()
