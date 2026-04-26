# 🧬 ViST-Graph: Visual-Spatial Graph Convolutional Network for Virtual Spatial Transcriptomics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**ViST-Graph** là một khung cấu trúc học sâu (deep learning framework) tiên phong, cho phép dự đoán biểu hiện gene không gian (spatial gene expression) trực tiếp từ các hình ảnh mô học H&E rẻ tiền. Bằng cách kết hợp trích xuất đặc trưng thị giác với mạng nơ-ron đồ thị (GCN), ViST-Graph mô phỏng sự giao tiếp không gian giữa các tế bào trong vi môi trường khối u.

Dự án tham dự **Hội thi Tin học trẻ toàn quốc (Bảng D3 - Phần mềm Sáng tạo)**.

## 🌟 Tính năng nổi bật
- **Graph-Based Reasoning:** Sử dụng thông điệp lan truyền (Message Passing) để tận dụng thông tin tương tác từ các tế bào lân cận.
- **Latent Space Denoising:** Nén gene qua kỹ thuật PCA để khử nhiễu dropout đặc trưng của hệ thống phân tích 10x Visium.
- **Checkerboard Spatial Split:** Giao thức đánh giá khắt khe kiểu bàn cờ, ngăn chặn tuyệt đối rò rỉ dữ liệu không gian (Spatial Leakage).
- **High Performance:** Đạt tương quan Pearson cực đại **R ≈ 0.77** trên các cấu trúc gene cốt lõi.
- **Clinical Dashboard:** Tích hợp giao diện Y tế số tự động giúp bác sĩ thao tác trực quan, giải thích AI (XAI) minh bạch.

## 🚀 Hướng dẫn cài đặt và sử dụng (Dành cho Ban Giám khảo)

### Bước 1: Tải mã nguồn và cài đặt môi trường
Mở Terminal / Command Prompt và chạy lần lượt các lệnh sau:

```bash
git clone https://github.com/tin-31/vist_graph.git
cd vist_graph
pip install -r requirements.txt
```
*(💡 Lưu ý: Đối với hệ điều hành macOS, khuyến nghị sử dụng lệnh `python -m pip install -r requirements.txt` để cài đặt vào đúng môi trường)*

### Bước 2: Khởi chạy Hệ thống chẩn đoán (Dashboard)
Để mở giao diện trực quan của sản phẩm, chạy lệnh:

```bash
streamlit run app.py
```
*(💡 Lưu ý: Trên một số hệ thống macOS, vui lòng sử dụng lệnh `python -m streamlit run app.py`)*

Ngay sau khi chạy lệnh, trình duyệt web sẽ tự động khởi chạy phần mềm tại địa chỉ: `http://localhost:8501`.

## 📂 Cấu trúc mã nguồn chính
- `app.py`: Mã nguồn Giao diện người dùng Web App (Sản phẩm phần mềm chính).
- `scripts/`: Thư mục chứa các kịch bản chạy đường ống (Pipeline) huấn luyện AI và trích xuất đặc trưng ResNet50.
- `vist_graph/`: Thư viện lõi chứa kiến trúc Mạng nơ-ron Đồ thị (GCN) được lập trình chuyên biệt cho dự án.
- `models/`: Nơi lưu trữ bộ trọng số mô hình tốt nhất (`.pth`) và file giải mã thành phần chính (`.pkl`).