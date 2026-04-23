import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class PathologyFeatureExtractor(nn.Module):
    """
    Trích xuất đặc trưng hình thái (Morphological Features) từ ảnh H&E
    Sử dụng ResNet50 pre-trained trên ImageNet, cắt bỏ lớp phân loại cuối.
    """
    def __init__(self):
        super().__init__()
        # Load weights chuẩn thay vì pre-trained=True (đã bị deprecate ở các bản PyTorch mới)
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.extractor = nn.Sequential(*list(resnet.children())[:-1])
        
        # Đóng băng trọng số để tiết kiệm RAM/VRAM
        for param in self.extractor.parameters():
            param.requires_grad = False

    def forward(self, x):
        # Trả về tensor 1D: [Batch, 2048] thay vì [Batch, 2048, 1, 1]
        return self.extractor(x).squeeze()

class ViST_GCN(nn.Module):
    """
    Mạng nơ-ron Đồ thị (Graph Convolutional Network) lõi của ViST-Graph.
    Thực hiện Message Passing trên ma trận kề thưa (Sparse Adjacency Matrix).
    """
    def __init__(self, in_feats=2048, hidden_feats=256, out_feats=50):
        super().__init__()
        self.linear1 = nn.Linear(in_feats, hidden_feats)
        self.linear2 = nn.Linear(hidden_feats, out_feats)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index):
        # Khởi tạo Ma trận Kề Thưa (Sparse Adjacency Matrix) trên cùng device với x
        num_nodes = x.size(0)
        val = torch.ones(edge_index.size(1), device=x.device)
        adj = torch.sparse_coo_tensor(edge_index, val, (num_nodes, num_nodes))
        
        # Tính bậc (Degree) của từng node để chuẩn hóa
        deg = torch.sparse.sum(adj, dim=1).to_dense()
        deg_inv = 1.0 / deg
        deg_inv[deg_inv == float('inf')] = 0
        
        # Layer 1: Cập nhật node dựa trên hàng xóm
        x = self.dropout(x)
        x = self.linear1(x)
        x = torch.sparse.mm(adj, x) * deg_inv.unsqueeze(1) 
        x = F.elu(x)
        
        # Layer 2: Xuất ra Không gian tiềm ẩn (PCA Latent Space)
        x = self.dropout(x)
        x = self.linear2(x)
        x = torch.sparse.mm(adj, x) * deg_inv.unsqueeze(1)
        
        return x