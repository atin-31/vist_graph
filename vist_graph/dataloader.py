import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class RawImageDataset(Dataset):
    """
    Trình tải dữ liệu lười (Lazy Loader) cho ảnh H&E từ file HDF5.
    Chỉ nạp ảnh vào RAM khi GPU yêu cầu để tránh tràn bộ nhớ.
    """
    def __init__(self, h5_path):
        self.h5_path = h5_path
        # Transform chuẩn hóa màu sắc theo hệ ImageNet
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        with h5py.File(self.h5_path, 'r') as h5f:
            return h5f['images'].shape[0]
            
    def __getitem__(self, idx):
        with h5py.File(self.h5_path, 'r') as h5f:
            img = h5f['images'][idx]
        return self.transform(img)

def create_checkerboard_mask(coords, grid_size=250):
    """
    Thuật toán phân tách không gian dạng bàn cờ (Checkerboard Split).
    Ngăn chặn tuyệt đối hiện tượng Rò rỉ Dữ liệu Không gian (Spatial Leakage).
    
    Args:
        coords (np.ndarray): Ma trận tọa độ [N, 2]
        grid_size (int): Kích thước ô lưới (pixel)
        
    Returns:
        torch.Tensor: Boolean mask cho tập Train (True là Train, False là Val)
    """
    grid_x = np.floor(coords[:, 0] / grid_size).astype(int)
    grid_y = np.floor(coords[:, 1] / grid_size).astype(int)
    
    # Ô chẵn làm Train, ô lẻ làm Validation
    train_mask = ((grid_x + grid_y) % 2 == 0)
    return torch.tensor(train_mask, dtype=torch.bool)