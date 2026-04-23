import argparse
import h5py
import torch
from torch.utils.data import DataLoader
import os
import sys

# Đảm bảo Python nhận diện được thư mục gốc ViST-Graph
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vist_graph.dataloader import RawImageDataset
from vist_graph.models import PathologyFeatureExtractor
from vist_graph.utils import build_spatial_graph, compress_expressions_pca

def main(args):
    # Tự động nhận diện phần cứng (Hỗ trợ cả CUDA cho Nvidia và MPS cho Mac Apple Silicon)
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"[SYSTEM] Khởi động Stage 1 & 2 trên thiết bị: {device}")

    # 1. Nén Gene (PCA)
    print(f"[INFO] Nạp dữ liệu từ: {args.h5_path}")
    with h5py.File(args.h5_path, 'r') as h5f:
        exprs_raw = h5f['expressions'][:]
        coords = h5f['coords'][:]

    latent_exprs, _, explained_var = compress_expressions_pca(
        exprs_raw, n_components=args.n_components, save_path=args.pca_model_path
    )
    print(f"[INFO] PCA nén thành {args.n_components} chiều. Thông tin giữ lại: {explained_var:.2f}%")

    # 2. Xây dựng Đồ thị
    edge_index = build_spatial_graph(coords, k_neighbors=args.k_neighbors)
    print(f"[INFO] Đồ thị KNN hoàn tất: {edge_index.shape[1]} cạnh.")

    # 3. Trích xuất Hình thái (ResNet50)
    dataset = RawImageDataset(args.h5_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = PathologyFeatureExtractor().to(device)
    model.eval()

    all_features = []
    print("[INFO] Bắt đầu trích xuất đặc trưng hình thái...")
    with torch.no_grad():
        for idx, imgs in enumerate(dataloader):
            imgs = imgs.to(device)
            feats = model(imgs)
            all_features.append(feats.cpu())
            if (idx + 1) % 10 == 0:
                print(f"  -> Xử lý batch {idx + 1}/{len(dataloader)}")

    img_features_tensor = torch.cat(all_features, dim=0)

    # 4. Đóng gói Cache
    cache_data = {
        'node_features': img_features_tensor,
        'node_targets': torch.tensor(latent_exprs, dtype=torch.float32),
        'edge_index': edge_index,
        'coords': coords
    }
    
    os.makedirs(os.path.dirname(args.output_cache), exist_ok=True)
    torch.save(cache_data, args.output_cache)
    print(f"\n[SUCCESS] Cache đóng băng tại: {args.output_cache}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 1 & 2: Feature Extraction & Graph Building")
    parser.add_argument('--h5_path', type=str, required=True, help="Đường dẫn file HDF5")
    parser.add_argument('--output_cache', type=str, default='data/vist_graph_cache.pt', help="File lưu cache")
    parser.add_argument('--pca_model_path', type=str, default='data/pca_model.pkl', help="File lưu PCA")
    parser.add_argument('--n_components', type=int, default=50, help="Số chiều PCA")
    parser.add_argument('--k_neighbors', type=int, default=6, help="Số hàng xóm KNN")
    parser.add_argument('--batch_size', type=int, default=128, help="Batch size trích xuất ảnh")
    args = parser.parse_args()
    main(args)