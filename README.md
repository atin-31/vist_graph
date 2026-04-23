# ViST-Graph: Visual-Spatial Graph Convolutional Network for Virtual Spatial Transcriptomics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**ViST-Graph** là một khung cấu trúc học sâu (deep learning framework) tiên phong, cho phép dự đoán biểu hiện gene không gian (spatial gene expression) trực tiếp từ các hình ảnh mô học H&E rẻ tiền. Bằng cách kết hợp trích xuất đặc trưng thị giác với mạng nơ-ron đồ thị (GCN), ViST-Graph mô phỏng sự giao tiếp giữa các tế bào trong vi môi trường khối u.

## 🌟 Tính năng nổi bật
- **Graph-Based Reasoning:** Sử dụng Message Passing để tận dụng thông tin từ các tế bào lân cận.
- **Latent Space Denoising:** Nén gene qua PCA để khử nhiễu dropout đặc trưng của 10x Visium.
- **Checkerboard Spatial Split:** Giao thức đánh giá khắt khe, ngăn chặn rò rỉ dữ liệu không gian (Spatial Leakage).
- **High Performance:** Đạt tương quan Pearson cực đại **R ≈ 0.77** trên các gene cấu trúc.

## 🚀 Cài đặt
```bash
git clone [https://github.com/yourusername/ViST-Graph.git](https://github.com/yourusername/ViST-Graph.git)
cd ViST-Graph
pip install -r requirements.txt