import numpy as np
import warnings
from scipy.stats import pearsonr

def calculate_pearson_r(preds, targets):
    """
    Tính toán Pearson Correlation trung bình cho tất cả các gene.
    Đã tích hợp cơ chế an toàn để bỏ qua các gene hằng số (phẳng).
    
    Args:
        preds (np.ndarray): Ma trận dự đoán [N_samples, N_genes]
        targets (np.ndarray): Ma trận Ground Truth [N_samples, N_genes]
        
    Returns:
        mean_r (float): Tương quan trung bình
        r_values (list): Danh sách tương quan của từng gene hợp lệ
    """
    r_values = []
    num_genes = preds.shape[1]
    
    # Tắt tạm thời các cảnh báo toán học của Scipy để terminal sạch sẽ
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(num_genes):
            # Kiểm tra độ lệch chuẩn: Nếu < 1e-8 nghĩa là gene không biến thiên (hằng số)
            if np.std(preds[:, i]) > 1e-8 and np.std(targets[:, i]) > 1e-8:
                r, _ = pearsonr(preds[:, i], targets[:, i])
                if not np.isnan(r):
                    r_values.append(r)
                    
    mean_r = np.mean(r_values) if len(r_values) > 0 else 0.0
    return mean_r, r_values