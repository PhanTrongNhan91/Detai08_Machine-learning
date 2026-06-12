# Đề tài 08: Điều độ Thang máy 5 tầng bằng Học Tăng Cường (Reinforcement Learning)

Dự án này triển khai mô phỏng và kiểm soát hệ thống điều độ thang máy 5 tầng dựa trên Học tăng cường (Reinforcement Learning - RL) và so sánh với các phương pháp Baseline (Random, Heuristic).

## 🚀 Các Tính Năng Nổi Bật
- **Môi trường MDP tự xây dựng**: Trạng thái 480 states sử dụng mã hóa Bitmask 5-bit cho yêu cầu cuộc gọi, theo dõi chính xác thời gian chờ (waiting time).
- **Thuật toán RL tự cài đặt từ đầu**: Hỗ trợ 4 Agents chính: Random, Heuristic (tầng gần nhất), Q-Learning, SARSA, và Double Q-Learning (khắc phục maximization bias).
- **Dashboard Mô phỏng Trực quan**: Viết bằng Streamlit, hỗ trợ animation chuyển động thời gian thực của cabin thang máy, bảng hiển thị live Q-values, tính năng **Replay episode** vừa chạy, và tab so sánh trực tiếp hiệu năng giữa các thuật toán.
- **Tập lệnh Kiểm thử & Tối ưu hóa**: Hệ thống Unit tests đầy đủ kiểm tra bộ mã hóa trạng thái (bijection), phần thưởng và tính tất định. Script tối ưu hóa siêu tham số (Hyperparameter Sweep).

---

## 🛠️ Hướng Dẫn Cài Đặt Môi Trường

### 1. Tạo và kích hoạt môi trường Conda
```bash
conda create -n elevator_rl python=3.10 -y
conda activate elevator_rl
```

### 2. Cài đặt các thư viện phụ thuộc
```bash
pip install numpy matplotlib streamlit pyyaml pandas pytest
```

---

## 🏃 Hướng Dẫn Chạy Chương Trình

> [!IMPORTANT]
> Hãy đảm bảo rằng bạn đang ở thư mục làm việc gốc của dự án (`ML/`) trước khi thực thi các lệnh dưới đây.

### 1. Chạy Huấn Luyện (Train)
Chạy script huấn luyện để huấn luyện 3 thuật toán RL (Q-Learning, SARSA, Double Q-Learning) trên 3 kịch bản lưu lượng cuộc gọi (`rare_calls`, `normal_calls`, `peak_hours`):
```bash
$env:PYTHONPATH="."
python experiments/train.py
```
*Các file Q-table và lịch sử huấn luyện dạng `.npy` và `.json` sẽ được lưu tự động trong thư mục `experiments/results/`.*

### 2. Chạy Đánh Giá (Evaluate)
Chạy đánh giá các agent trên 10 seed đánh giá độc lập để in bảng so sánh hiệu năng và lưu kết quả:
```bash
$env:PYTHONPATH="."
python experiments/evaluate.py
```
*Kết quả đánh giá chi tiết sẽ được ghi vào file `experiments/results/evaluation_results.json`.*

### 3. Tạo Đồ Thị Trực Quan (Visualization)
Tạo biểu đồ đường cong học tập (Learning Curves) và bản đồ chính sách tối ưu (Policy Heatmap):
```bash
$env:PYTHONPATH="."
python visualization/plots.py
```
*Các hình ảnh đồ thị được lưu trữ trong thư mục `reports/figures/`.*

### 4. Khởi Chạy Dashboard Mô Phỏng (Demo)
Khởi chạy giao diện web tương tác thời gian thực bằng Streamlit:
```bash
streamlit run dashboard/app.py
```

### 5. Chạy Kiểm Thử (Unit Tests)
Để xác minh tính đúng đắn của môi trường, phần thưởng và bộ mã hóa trạng thái, hãy chạy suite test:
```bash
python -m pytest tests/
```

---

## 📁 Cấu Trúc Thư Mục Dự Án
```text
ML/
├── agents/                  # Các thuật toán điều khiển (Random, Heuristic, Q-Learning, SARSA, Double Q)
├── envs/                    # Môi trường mô phỏng thang máy (Custom Gym-like Env)
├── experiments/             # Tập lệnh training, evaluation, sweep và các config YAML
│   ├── results/             # Nơi lưu trữ bảng Q-table (.npy) và kết quả đánh giá (.json)
│   └── configs.yaml         # File cấu hình tham số môi trường và siêu tham số huấn luyện
├── dashboard/               # Giao diện web demo Streamlit
│   └── app.py               # File chính chạy ứng dụng Streamlit
├── reports/                 # Báo cáo kết quả và hình vẽ đồ thị
│   ├── figures/             # Các đồ thị kết quả học tập và policy heatmap
│   └── final_report.md      # Báo cáo chi tiết đề tài
├── tests/                   # Các file unit tests kiểm thử môi trường
└── README.md                # Hướng dẫn sử dụng và tái lập dự án
```
