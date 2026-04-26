import argparse
import torch
import torch.nn as nn
import wandb
import h5py
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vist_graph.models import ViST_GCN
from vist_graph.dataloader import create_checkerboard_mask
from vist_graph.utils import inverse_pca
from vist_graph.metrics import calculate_pearson_r

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"[SYSTEM] Khởi động Stage 3 (GCN Training) trên thiết bị: {device}")

    # 1. Chuẩn bị Dữ liệu
    cache = torch.load(args.cache_path, map_location='cpu', weights_only=False)
    X = cache['node_features'].float().to(device)
    Y = cache['node_targets'].float().to(device)
    edge_index = cache['edge_index'].to(device)
    coords = cache['coords'].numpy() if isinstance(cache['coords'], torch.Tensor) else cache['coords']

    # Checkerboard Split
    train_mask_np = create_checkerboard_mask(coords, grid_size=args.grid_size).numpy()
    train_mask = torch.tensor(train_mask_np, device=device)
    val_mask = ~train_mask

    # 2. Khởi tạo Mạng và WandB
    model = ViST_GCN(in_feats=2048, hidden_feats=args.hidden_feats, out_feats=args.out_feats).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    criterion = nn.MSELoss()

    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))

    # 3. Vòng lặp Huấn luyện
    print("[INFO] Bắt đầu huấn luyện Đồ thị...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        preds = model(X, edge_index)
        loss = criterion(preds[train_mask], Y[train_mask])
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(preds[val_mask], Y[val_mask])
            print(f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")
            wandb.log({"train_loss": loss.item(), "val_loss": val_loss.item(), "epoch": epoch})

    # 4. Thẩm định Tổng lực (Grand Validation)
    print("\n[INFO] Đang bung lụa PCA và tính toán Pearson R...")
    model.eval()
    with torch.no_grad():
        final_latent_preds = model(X, edge_index).cpu().numpy()

    preds_1000 = inverse_pca(final_latent_preds, args.pca_model_path)

    # Đọc Ground truth gốc
    with h5py.File(args.h5_path, 'r') as h5f:
        gt_1000 = h5f['expressions'][:]

    val_indices = val_mask.cpu().numpy()
    mean_r, r_values = calculate_pearson_r(preds_1000[val_indices], gt_1000[val_indices])

    print(f"==================================================")
    print(f"[KẾT QUẢ CỐT LÕI] Mean Pearson R: {mean_r:.4f}")
    print(f"[KẾT QUẢ CỐT LÕI] Peak Pearson R (Tốt nhất): {np.max(r_values):.4f}")
    print(f"==================================================")
    
    wandb.log({"mean_pearson_r": mean_r, "peak_pearson_r": np.max(r_values)})
    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 3: GCN Training & Validation")
    parser.add_argument('--cache_path', type=str, default='data/vist_graph_cache.pt')
    parser.add_argument('--h5_path', type=str, required=True, help="Đường dẫn HDF5 gốc để lấy Ground Truth")
    parser.add_argument('--pca_model_path', type=str, default='data/pca_model.pkl')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--grid_size', type=int, default=250)
    parser.add_argument('--hidden_feats', type=int, default=256)
    parser.add_argument('--out_feats', type=int, default=50)
    parser.add_argument('--wandb_project', type=str, default='ViST_Nature_Project')
    parser.add_argument('--wandb_run_name', type=str, default='ViST_Graph_CLI_Run')
    args = parser.parse_args()
    main(args)