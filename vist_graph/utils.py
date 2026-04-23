import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
import joblib

def build_spatial_graph(coords, k_neighbors=6):
    """
    Xây dựng ma trận kề dựa trên tọa độ vật lý (KNN Graph).
    Mô phỏng mạng lưới giao tiếp không gian của các tế bào.
    """
    # Tạo đồ thị KNN với K lân cận (6 là mô hình lục giác chuẩn của Visium)
    A = kneighbors_graph(coords, k_neighbors, mode='connectivity', include_self=True)
    adj_matrix = A.toarray()
    
    # Chuyển đổi thành dạng Edge Index cho PyTorch Sparse Tensor
    edges = np.column_stack(np.where(adj_matrix == 1))
    edge_index = torch.tensor(edges.T, dtype=torch.long)
    return edge_index

def compress_expressions_pca(exprs, n_components=50, save_path=None):
    """
    Nén 1000 gene nguyên thủy thành các Siêu gene (Metagenes) bằng PCA.
    Giúp loại bỏ Zero-dropout và giữ lại các con đường tín hiệu cốt lõi.
    """
    pca = PCA(n_components=n_components, random_state=42)
    latent_space = pca.fit_transform(exprs)
    
    if save_path:
        joblib.dump(pca, save_path)
        
    explained_var = np.sum(pca.explained_variance_ratio_) * 100
    return latent_space, pca, explained_var

def inverse_pca(latent_preds, pca_model_path):
    """
    Bung dữ liệu từ Không gian Tiềm ẩn (50 chiều) về lại 1000 gene ban đầu.
    """
    pca = joblib.load(pca_model_path)
    return pca.inverse_transform(latent_preds)