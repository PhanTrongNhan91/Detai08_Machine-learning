# BÁO CÁO ĐỀ TÀI: ĐIỀU ĐỘ THANG MÁY 5 TẦNG BẰNG HỌC TĂNG CƯỜNG (REINFORCEMENT LEARNING)

**Nhóm thực hiện**: Đề tài 08
**Trọng tâm kỹ thuật**: Bitmask yêu cầu tầng, Waiting time tracking, Heuristic Baseline, Q-Learning, SARSA, Double Q-Learning.

---

## I. Phát biểu bài toán
Trong các tòa nhà hiện đại, việc điều phối thang máy (elevator dispatching) hiệu quả là một bài toán tối ưu hóa tổ hợp phức tạp. Mục tiêu là phục vụ hành khách nhanh nhất có thể, giảm thiểu thời gian chờ đợi (waiting time) và tiêu thụ điện năng (số bước di chuyển không cần thiết).

- **Agent**: Bộ điều khiển thang máy (Elevator Controller). Agent đưa ra quyết định di chuyển lên, xuống, mở cửa hoặc đứng chờ tại mỗi bước thời gian.
- **Môi trường (Environment)**: Tòa nhà 5 tầng (từ tầng 0 đến tầng 4), thang máy di chuyển giữa các tầng và nhận yêu cầu gọi tầng từ hành khách. Các cuộc gọi được tạo ra ngẫu nhiên dựa trên xác suất spawn $p$.
- **Mục tiêu dài hạn**: Tối đa hóa phần thưởng tích lũy (cumulative reward), tương đương với việc giảm tối đa thời gian chờ của hành khách, phục vụ được nhiều yêu cầu nhất, và triệt tiêu hoàn toàn các hành động sai hoặc phạm biên.

---

## II. Thiết kế MDP (Markov Decision Process)
Để giải quyết bài toán bằng Học tăng cường, chúng tôi mô hình hóa hệ thống dưới dạng MDP như sau:

### 1. Trạng thái (State)
Trạng thái $s$ tại bước $t$ được định nghĩa bằng bộ ba:
$$s = (\text{floor}, \text{direction}, \text{calls\_mask})$$
Trong đó:
- $\text{floor} \in \{0, 1, 2, 3, 4\}$: Vị trí tầng hiện tại của thang máy (5 tầng).
- $\text{direction} \in \{0 (\text{up}), 1 (\text{down}), 2 (\text{idle})\}$: Hướng di chuyển hiện tại.
- $\text{calls\_mask} \in \{0, \dots, 31\}$: Mã hóa bitmask 5-bit biểu diễn yêu cầu gọi tầng. Bit thứ $i$ nhận giá trị 1 nếu tầng $i$ đang có cuộc gọi chờ phục vụ, ngược lại nhận giá trị 0.
  - *Ví dụ*: `calls_mask = 5` (mã nhị phân `00101`) có nghĩa là tầng 0 và tầng 2 đang có cuộc gọi yêu cầu.
  - Giới hạn tối đa số cuộc gọi đồng thời là $3$ (mặc định cho pattern trung bình) để giúp quá trình hội tụ nhanh hơn.

**Kích thước không gian trạng thái**: $5 \times 3 \times 32 = 480$ trạng thái.

### 2. Hành động (Action)
Bộ điều khiển có 4 hành động khả thi:
- `0 (UP)`: Di chuyển lên 1 tầng. Hướng chuyển thành `UP`.
- `1 (DOWN)`: Di chuyển xuống 1 tầng. Hướng chuyển thành `DOWN`.
- `2 (OPEN_DOOR)`: Mở cửa tại tầng hiện tại để đón/trả khách. Hướng chuyển thành `IDLE`.
- `3 (WAIT)`: Chờ tại chỗ không di chuyển. Hướng chuyển thành `IDLE`.

### 3. Hàm phần thưởng (Reward Function)
Thiết kế phần thưởng nhằm định hướng Agent phục vụ cuộc gọi nhanh nhất và tránh hành vi không hợp lệ:
- **Phạt chờ đợi mỗi bước**: $- (\text{số yêu cầu đang chờ})$ tại mỗi bước thời gian. Điều này ép Agent phải giải phóng hàng đợi cuộc gọi càng sớm càng tốt.
- **Thưởng mở cửa đúng tầng**: $+10$ khi thực hiện hành động `OPEN_DOOR` tại tầng có cuộc gọi (đồng thời xóa bit gọi tầng tương ứng).
- **Phạt mở cửa sai tầng**: $-5$ nếu `OPEN_DOOR` tại tầng không có yêu cầu.
- **Phạt phạm biên**: $-5$ nếu đi lên (`UP`) từ tầng 4 hoặc đi xuống (`DOWN`) từ tầng 0. Khi đó thang máy đứng yên tại chỗ.
- **Thưởng hoàn thành**: $+30$ nếu xóa hoàn toàn các yêu cầu đang chờ (tức là `calls_mask` từ $>0$ chuyển về $0$).
- **Phạt chờ lãng phí**: $-3$ nếu chọn hành động `WAIT` khi đang có ít nhất một yêu cầu trong hệ thống.

### 4. Động học môi trường (Transition Dynamics) & Giả định Markov
Tại mỗi bước thời gian, môi trường thực hiện:
1. Áp dụng hành động của Agent để cập nhật vị trí và hướng thang máy.
2. Kiểm tra phục vụ cuộc gọi (nếu mở cửa đúng tầng).
3. Tạo cuộc gọi mới ngẫu nhiên tại các tầng chưa có cuộc gọi với xác suất $p$, đảm bảo không vượt quá số cuộc gọi đồng thời tối đa.
4. Tăng bước thời gian của episode lên 1. Episode kết thúc sau 100 bước.

**Giả định Markov**: Trạng thái hiện tại $s_t = (\text{floor}, \text{direction}, \text{calls\_mask})$ chứa đầy đủ thông tin để quyết định hành động tối ưu tiếp theo mà không cần biết lịch sử hành trình trước đó. Giả định này hoàn toàn hợp lệ vì thông tin vị trí thang máy, hướng đi hiện tại và danh sách các yêu cầu gọi tầng hiện hữu là đủ để xác định tầng tiếp theo cần đến.

---

## III. Thuật toán tự cài đặt
Chúng tôi tự phát triển hoàn toàn các thuật toán từ đầu không sử dụng các thư viện Agent RL có sẵn:

### 1. Random Agent
Chọn hành động ngẫu nhiên đều từ không gian hành động $\{0, 1, 2, 3\}$. Đây là baseline cơ bản nhất để đánh giá hiệu quả học tập.

### 2. Heuristic Agent
Thuật toán Heuristic được thiết kế theo nguyên tắc "Di chuyển đến tầng gọi gần nhất":
- Nếu không có cuộc gọi nào: chọn hành động `WAIT`.
- Nếu tầng hiện tại đang có cuộc gọi: chọn hành động `OPEN_DOOR` để phục vụ.
- Nếu có cuộc gọi ở các tầng khác: tính khoảng cách tuyệt đối từ tầng hiện tại đến các tầng gọi đó. Chọn tầng có khoảng cách ngắn nhất để di chuyển đến.
- *Xử lý hòa (Tie-breaking)*: Nếu khoảng cách bằng nhau ở hai hướng (ví dụ: đang ở tầng 2, có cuộc gọi ở tầng 1 và tầng 3), Agent sẽ ưu tiên chọn hướng đi trùng với hướng di chuyển hiện tại (`direction`).

### 3. Q-Learning
Thuật toán học temporal-difference (TD) off-policy cập nhật bảng Q-table thông qua công thức:
$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s,a) \right]$$
Với trạng thái kết thúc (terminal state), target cập nhật chỉ là $r$.
Chúng tôi sử dụng chiến lược khai phá $\epsilon$-greedy, với $\epsilon$ giảm dần qua mỗi episode để chuyển dần từ khai phá sang khai thác.

### 4. SARSA
Thuật toán học TD on-policy cập nhật dựa trên hành động thực tế tiếp theo $a'$ được chọn bởi chính policy hiện tại của Agent:
$$Q(s,a) \leftarrow Q(s,a) + \alpha \left[ r + \gamma Q(s', a') - Q(s,a) \right]$$

### 5. Double Q-Learning
Để khắc phục hiện tượng ước lượng quá cao (maximization bias) của Q-learning, chúng tôi duy trì hai bảng giá trị độc lập $Q_A$ và $Q_B$. Tại mỗi bước cập nhật, một trong hai bảng được chọn ngẫu nhiên để cập nhật bằng cách sử dụng bảng còn lại làm bộ ước lượng giá trị:
- Nếu cập nhật $Q_A$: $a^* = \arg\max_a Q_A(s', a)$, cập nhật bằng target $r + \gamma Q_B(s', a^*)$.
- Nếu cập nhật $Q_B$: $b^* = \arg\max_a Q_B(s', a)$, cập nhật bằng target $r + \gamma Q_A(s', b^*)$.

---

## IV. Thiết kế chuẩn hóa & Kiểm thử môi trường

### 1. Hàm Mã hóa / Giải mã Trạng thái Nhất quán
Để đảm bảo tính nhất quán của Q-table giữa các Agent và môi trường theo mô hình "Single Source of Truth", chúng tôi đã tách biệt bộ mã hóa trạng thái thành hai hàm độc lập trong `envs/custom_env.py`:
*   `encode_state(state)`: Chuyển đổi bộ ba $(floor, direction, calls\_mask)$ thành một chỉ số duy nhất trong khoảng $[0, 479]$ theo công thức:
    $$idx = floor \times 96 + direction \times 32 + calls\_mask$$
*   `decode_state(state_idx)`: Giải mã chỉ số $[0, 479]$ ngược lại thành trạng thái gốc $(floor, direction, calls\_mask)$ bằng phép toán chia nguyên và chia dư.

Các class Agent (`QLearningAgent`, `SarsaAgent`, `DoubleQLearningAgent`) hiện đã loại bỏ các phương thức mã hóa nội bộ lặp lại và nhập trực tiếp hai hàm chuẩn trên để thao tác với bảng Q-table.

### 2. Action Masking (Che chắn hành động không hợp lệ)
Chúng tôi đã tích hợp phương thức `get_valid_actions(state)` vào môi trường. Khi thang máy ở tầng biên (tầng 0 hoặc tầng 4), hành động di chuyển vượt biên (chọn `DOWN` ở tầng 0 hoặc `UP` ở tầng 4) sẽ bị loại bỏ khỏi danh sách các hành động hợp lệ.
*   **Lợi ích:** Các Agent được huấn luyện và đánh giá bằng cách truyền danh sách hành động hợp lệ (`valid_actions`). Agent chỉ chọn hành động ngẫu nhiên (khi khám phá) hoặc hành động tối ưu (khi khai thác) từ danh sách này. Nhờ đó, số lần phạm biên giảm hoàn toàn về 0 bước, giúp tăng tốc độ hội tụ và tránh hao phí điểm phạt không đáng có.

### 3. Kiểm thử tự động (Unit Tests)
Chúng tôi xây dựng các file kiểm thử tự động tại thư mục `tests/`:
1.  **`test_encoder.py`**: Kiểm thử tính song ánh (bijective) của cả hàm độc lập `encode_state/decode_state` và các phương thức tương ứng trên lớp `ElevatorEnv` trên toàn bộ 480 trạng thái.
2.  **`test_rewards.py`**: Kiểm thử tính chính xác của hàm phần thưởng (phạt mở cửa sai, phạt phạm biên, thưởng đón khách, thưởng dọn sạch hàng chờ).
3.  **`test_env.py`**: Kiểm thử tính tất định khi cấu hình seed ngẫu nhiên, giới hạn cuộc gọi tối đa và điều kiện dừng episode sau đúng 100 bước.

Kết quả chạy kiểm thử thực tế đạt **6/6 bài test thành công (OK)**.

---

## V. Kết quả thực nghiệm và so sánh

Chúng tôi tiến hành đánh giá tất cả các thuật toán trên **10 seed đánh giá độc lập** (quy định trong `configs.yaml`). 
*   **Số lượng episodes:** Huấn luyện **5000 episodes** (500,000 bước) với chiến lược $\epsilon$-greedy giảm dần (epsilon decay = 0.999).
*   **Đồ thị đường cong học tập:** Được cập nhật thêm **vùng tô bóng độ lệch chuẩn (standard deviation shading)** phản ánh độ ổn định và phương sai giữa các bước huấn luyện, trực quan hóa mức độ phân tán của phần thưởng.
*   **Số bước trung bình mỗi tập (Average Steps per Episode):** Cố định đúng **100 bước** đối với tất cả các tác tử (do kịch bản kết thúc ở 100 bước cố định).

Dưới đây là kết quả đánh giá chi tiết (trung bình $\pm$ độ lệch chuẩn - std) trên cả 3 kịch bản lưu lượng sau khi áp dụng **Action Masking**:

### 1. Kịch bản: Lưu lượng thấp (Rare Calls, p = 0.05, max_active_calls = 2)

| Thuật toán | Phần thưởng (Reward) | Số cuộc gọi phục vụ | Tỉ lệ hoàn thành cuộc gọi | Thời gian chờ TB (bước) | Lỗi phạm biên | Tỉ lệ mở cửa sai |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | $-211.9 \pm 90.4$ | $2.7 \pm 1.5$ | $59.8\% \pm 27.2\%$ | $22.84 \pm 13.79$ | $0.0 \pm 0.0$ | $89.8\% \pm 6.1\%$ |
| **Heuristic** | $181.8 \pm 73.2$ | $5.3 \pm 2.2$ | $100.0\% \pm 0.0\%$ | $2.93 \pm 0.80$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Q-Learning** | **$183.7 \pm 76.6$** | $5.3 \pm 2.2$ | $100.0\% \pm 0.0\%$ | **$2.55 \pm 0.71$** | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **SARSA** | $177.7 \pm 64.7$ | $5.2 \pm 2.2$ | $98.3\% \pm 5.0\%$ | $2.82 \pm 0.54$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Double Q-Learning** | $182.9 \pm 71.0$ | $5.3 \pm 2.2$ | $100.0\% \pm 0.0\%$ | $2.67 \pm 0.68$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |

### 2. Kịch bản: Lưu lượng trung bình (Normal Calls, p = 0.20, max_active_calls = 3)

| Thuật toán | Phần thưởng (Reward) | Số cuộc gọi phục vụ | Tỉ lệ hoàn thành cuộc gọi | Thời gian chờ TB (bước) | Lỗi phạm biên | Tỉ lệ mở cửa sai |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | $-321.2 \pm 73.5$ | $8.0 \pm 2.5$ | $74.0\% \pm 8.1\%$ | $21.56 \pm 5.00$ | $0.0 \pm 0.0$ | $69.0\% \pm 13.2\%$ |
| **Heuristic** | $453.9 \pm 85.6$ | $19.9 \pm 4.9$ | $96.9\% \pm 4.4\%$ | $3.46 \pm 0.76$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Q-Learning** | $462.8 \pm 89.6$ | $19.6 \pm 4.8$ | $95.6\% \pm 2.5\%$ | $3.37 \pm 0.65$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **SARSA** | $473.8 \pm 60.5$ | $19.8 \pm 5.8$ | $94.8\% \pm 3.0\%$ | $3.27 \pm 0.73$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Double Q-Learning** | **$486.6 \pm 63.0$** | $19.5 \pm 4.9$ | $95.6\% \pm 2.5\%$ | **$3.19 \pm 0.60$** | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |

### 3. Kịch bản: Giờ cao điểm (Peak Hours, p = 0.50, max_active_calls = 4)

| Thuật toán | Phần thưởng (Reward) | Số cuộc gọi phục vụ | Tỉ lệ hoàn thành cuộc gọi | Thời gian chờ TB (bước) | Lỗi phạm biên | Tỉ lệ mở cửa sai |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random** | $-370.5 \pm 39.5$ | $14.4 \pm 1.4$ | $79.0\% \pm 3.0\%$ | $18.83 \pm 3.84$ | $0.0 \pm 0.0$ | $46.2\% \pm 7.0\%$ |
| **Heuristic** | $293.2 \pm 73.8$ | $44.7 \pm 2.6$ | $95.1\% \pm 2.0\%$ | $5.17 \pm 0.66$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Q-Learning** | **$312.4 \pm 100.6$** | $45.0 \pm 2.6$ | $94.9\% \pm 2.2\%$ | **$4.94 \pm 0.54$** | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **SARSA** | $299.0 \pm 49.0$ | $44.4 \pm 2.3$ | $94.9\% \pm 2.1\%$ | $5.10 \pm 0.43$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |
| **Double Q-Learning** | $247.2 \pm 61.9$ | $44.2 \pm 2.2$ | $94.1\% \pm 1.7\%$ | $5.51 \pm 0.48$ | $0.0 \pm 0.0$ | $0.0\% \pm 0.0\%$ |

### Nhận xét & Phân tích chuyên sâu:
1.  **Triệt tiêu lỗi phạm biên:** Sau khi tích hợp Action Masking, số lỗi phạm biên trung bình của **tất cả các agent (bao gồm cả Random)** đã giảm từ khoảng $11.9$ xuống chính xác **$0.0 \pm 0.0$**. Điều này gián tiếp cải thiện điểm reward tích lũy của Random Agent và giúp các tác tử RL tập trung học các hành động điều phối thay vì mất thời gian học cách không đi đâm tường.
2.  **Ưu điểm của Double Q-Learning & Q-Learning:** 
    *   **Double Q-Learning** duy trì hai bảng độc lập ($Q_A$ và $Q_B$) nhằm giải quyết lỗi ước lượng quá cao (maximization bias) của Q-Learning chuẩn. Ở kịch bản **Lưu lượng trung bình**, Double Q-Learning vượt trội hơn hẳn khi đạt reward trung bình cao nhất **$486.6$** và rút ngắn thời gian chờ trung bình xuống thấp nhất **$3.19$ bước**. Đặc biệt, tỉ lệ mở cửa sai của Double Q-Learning đã giảm từ **10.1% xuống 0.0%** nhờ áp dụng Action Masking vào cả bước cập nhật giá trị (Bellman update) thay vì chỉ ở bước chọn hành động.
    *   **Q-Learning** cho thấy tính tối ưu ở kịch bản **Giờ cao điểm** khi đạt reward **$312.4$** và thời gian chờ trung bình **$4.94$ bước** (vượt trội hơn Heuristic là $5.17$ bước). Việc áp dụng bootstrap ở cuối episode (khi truncated) giúp tác tử ước lượng chính xác giá trị của các trạng thái biên.

---

## VI. Phân tích chính sách (Policy Heatmap)

Chính sách tối ưu được phân tích thông qua Policy Heatmap cải tiến biểu diễn cho cả **3 hướng di chuyển** (`UP`, `DOWN`, `IDLE`) khi chỉ có 1 yêu cầu gọi tầng đơn lẻ:

1.  **Trạng thái Thang máy đứng yên (`Direction = IDLE`):**
    *   Nếu tầng thang máy bằng tầng gọi ($f = c$), chọn `OPEN_DOOR` (màu xanh lá) để đón khách ngay.
    *   Nếu tầng gọi cao hơn ($f < c$), chọn `UP` (màu xanh dương).
    *   Nếu tầng gọi thấp hơn ($f > c$), chọn `DOWN` (màu đỏ).
    *   Heatmap thể hiện đường chéo đối xứng hoàn hảo của hành động `OPEN_DOOR`, hai tam giác hành động `UP` và `DOWN` phân bố hợp lý.
2.  **Trạng thái Thang máy đang đi lên (`Direction = UP`):**
    *   Ngay cả khi cuộc gọi nằm dưới tầng hiện tại, nếu hướng đang là `UP`, tác tử vẫn ưu tiên hoàn thành hành trình đi lên hoặc mở cửa nếu gặp cuộc gọi cùng tầng. Tuy nhiên, nhờ thuật toán đã hội tụ tối ưu, tác tử nhanh chóng chuyển hướng đón khách.
3.  **Trạng thái Thang máy đang đi xuống (`Direction = DOWN`):**
    *   Tương tự, tác tử ưu tiên di chuyển xuống dưới để đón khách. Hành vi này hoàn toàn tương thích với các thuật toán điều phối thang máy thực tế, tránh đổi hướng đột ngột gây hư hỏng cơ khí.

---

## VII. Hướng dẫn vận hành dự án

### 1. Chuẩn bị môi trường
Cài đặt các thư viện cần thiết:
```bash
pip install streamlit matplotlib pyyaml pandas numpy
```

### 2. Chạy Huấn luyện (Train)
Chạy script huấn luyện để tạo các file Q-table cho 3 kịch bản lưu lượng cuộc gọi:
```bash
$env:PYTHONPATH="."
python experiments/train.py
```

### 3. Chạy Đánh giá (Evaluate)
Chạy đánh giá các agent trên 10 seed và in bảng so sánh hiệu năng:
```bash
$env:PYTHONPATH="."
python experiments/evaluate.py
```

### 4. Chạy tối ưu hóa tham số (Sweep)
Chạy tối ưu hóa tham số để tìm cấu hình học tốt nhất:
```bash
$env:PYTHONPATH="."
python experiments/sweep.py
```

### 5. Khởi chạy Dashboard Mô phỏng (Demo)
Khởi chạy giao diện trực quan hóa thang máy thời gian thực và so sánh trực tiếp các Agent:
```bash
streamlit run dashboard/app.py
```
Giao diện web hiển thị:
- Giao diện cabin chuyển động mượt mà và các đèn tín hiệu gọi tầng nhấp nháy.
- Thống kê thời gian chờ (Waiting Time Live) của từng cuộc gọi được vẽ dưới dạng biểu đồ cột.
- Bảng lịch sử chạy chi tiết (**Replay Log**) hiển thị rõ hành động, phần thưởng của từng bước đi và highlight bước đang được replay.
- Cho phép đổi trực tiếp thuật toán điều khiển (Random, Heuristic, Q-Learning, SARSA, Double Q) và tốc độ mô phỏng ngay khi chương trình đang chạy.
