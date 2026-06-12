import os
import time
import yaml
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Adjust python path
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from envs.custom_env import ElevatorEnv
from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.double_q_learning import DoubleQLearningAgent

st.set_page_config(
    page_title="Elevator RL Dispatcher",
    page_icon="🛗",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B, #FF8F8F);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #FF4B4B;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #333;
    }
    .metric-lbl {
        color: #777;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-title">Học Tăng Cường Điều Độ Thang Máy 5 Tầng</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Đề tài 08: Bitmask yêu cầu tầng, waiting time, heuristic baseline</div>', unsafe_allow_html=True)

# ----------------- SIDEBAR CONFIG -----------------
st.sidebar.header("Cấu hình mô phỏng")

pattern_option = st.sidebar.selectbox(
    "Pattern lưu lượng cuộc gọi",
    ["normal_calls", "rare_calls", "peak_hours"],
    format_func=lambda x: {
        "normal_calls": "Lưu lượng trung bình (p = 0.2)",
        "rare_calls": "Lưu lượng thấp (p = 0.05)",
        "peak_hours": "Giờ cao điểm (p = 0.5)"
    }[x]
)

agent_option = st.sidebar.selectbox(
    "Thuật toán điều khiển",
    ["Random", "Heuristic", "Q-Learning", "SARSA", "Double Q-Learning"]
)

# Load configuration details
config_path = "experiments/configs.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

pattern_params = config["environments"][pattern_option]

# Initialize or get env
@st.cache_resource
def load_agent(agent_name, pattern):
    action_size = 4
    if agent_name == "Random":
        return RandomAgent(action_size, seed=42)
    elif agent_name == "Heuristic":
        return HeuristicAgent(action_size)
    elif agent_name == "Q-Learning":
        agent = QLearningAgent(action_size)
        q_path = f"experiments/results/q_learning_{pattern}_q_table.npy"
        if os.path.exists(q_path):
            agent.q_table = np.load(q_path)
        return agent
    elif agent_name == "SARSA":
        agent = SarsaAgent(action_size)
        q_path = f"experiments/results/sarsa_{pattern}_q_table.npy"
        if os.path.exists(q_path):
            agent.q_table = np.load(q_path)
        return agent
    elif agent_name == "Double Q-Learning":
        agent = DoubleQLearningAgent(action_size)
        q_path = f"experiments/results/double_q_{pattern}_q_table.npy"
        if os.path.exists(q_path):
            agent.q_a = np.load(q_path)
            agent.q_b = agent.q_a.copy()
        return agent
    return None

agent = load_agent(agent_option, pattern_option)

# Speed slider
# Speed slider
delay = st.sidebar.slider("Tốc độ mô phỏng (giây/bước)", 0.05, 1.0, 0.25, step=0.05)

# Session state initialization
if "env" not in st.session_state or st.session_state.get("current_pattern") != pattern_option:
    st.session_state.env = ElevatorEnv(
        spawn_prob=pattern_params['spawn_prob'],
        max_active_calls=pattern_params['max_active_calls'],
        seed=101
    )
    st.session_state.current_pattern = pattern_option
    st.session_state.state, _ = st.session_state.env.reset()
    st.session_state.step_count = 0
    st.session_state.history = []
    st.session_state.run_finished = False
    st.session_state.running = False
    st.session_state.replaying = False
    st.session_state.replay_step = 0

env = st.session_state.env

# Buttons
col_btn1, col_btn2, col_btn3 = st.sidebar.columns(3)
with col_btn1:
    btn_start = st.button("Chạy")
with col_btn2:
    btn_pause = st.button("Dừng")
with col_btn3:
    btn_reset = st.button("Reset")

if btn_reset:
    st.session_state.state, _ = env.reset()
    st.session_state.step_count = 0
    st.session_state.history = []
    st.session_state.run_finished = False
    st.session_state.running = False
    st.session_state.replaying = False
    st.session_state.replay_step = 0
    st.rerun()

# Replay Sidebar Buttons
st.sidebar.markdown("---")
if len(st.session_state.history) > 0:
    if st.sidebar.button("🔁 Replay episode"):
        st.session_state.replaying = True
        st.session_state.replay_step = 0
        st.rerun()

if st.session_state.get("replaying", False):
    st.sidebar.info(f"🔄 Đang Replay: Bước {st.session_state.replay_step}/{len(st.session_state.history)}")
    if st.sidebar.button("⏹ Dừng Replay"):
        st.session_state.replaying = False
        st.session_state.replay_step = 0
        st.rerun()

# Control loop trigger
if btn_start:
    st.session_state.running = True
    st.session_state.replaying = False  # Stop replay if start is clicked
if btn_pause:
    st.session_state.running = False

# ----------------- MAIN LAYOUT -----------------

col_left, col_right = st.columns([1, 1])

# Run loop if active (and not replaying)
if st.session_state.running and not st.session_state.run_finished and not st.session_state.get("replaying", False):
    # We want to run up to 100 steps
    if st.session_state.step_count < 100:
        valid_actions = env.get_valid_actions(st.session_state.state)
        action = agent.act(st.session_state.state, valid_actions=valid_actions, evaluation=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        
        # Save step details
        st.session_state.history.append({
            "step": st.session_state.step_count,
            "floor": st.session_state.state[0],
            "direction": env.action_names[st.session_state.state[1]] if st.session_state.state[1] in env.action_names else "IDLE",
            "calls_mask": st.session_state.state[2],
            "action": env.action_names[action],
            "reward": reward,
            "total_reward": env.total_reward,
            "waiting_times": info["served_waiting_times"].copy(),
            "invalid_actions": info["invalid_action_count"],
            "served": info["total_served_calls"],
            "total_calls": info["total_generated_calls"],
            "total_open": info["total_door_openings"],
            "wrong_open": info["incorrect_door_openings"]
        })
        
        st.session_state.state = next_state
        st.session_state.step_count += 1
        
        if terminated or truncated:
            st.session_state.run_finished = True
            st.session_state.running = False
            
        time.sleep(delay)
        st.rerun()

# Extract values depending on whether we are in replay mode or normal mode
is_replay = st.session_state.get("replaying", False)
replay_step = st.session_state.get("replay_step", 0)

if is_replay and len(st.session_state.history) > 0:
    if replay_step >= len(st.session_state.history):
        replay_step = len(st.session_state.history) - 1
        st.session_state.replaying = False
        st.session_state.replay_step = 0
        
    step_data = st.session_state.history[replay_step]
    
    floor_val = step_data["floor"]
    direction_str = step_data["direction"]
    calls_mask_val = step_data["calls_mask"]
    step_count_val = step_data["step"]
    action_str = step_data["action"]
    reward_val = step_data["reward"]
    total_reward_val = step_data["total_reward"]
    served_waiting_times = step_data["waiting_times"]
    invalid_action_count = step_data["invalid_actions"]
    total_served_calls = step_data["served"]
    total_generated_calls = step_data.get("total_calls", total_served_calls + bin(calls_mask_val).count('1'))
    total_door_openings = step_data["total_open"]
    incorrect_door_openings = step_data["wrong_open"]
else:
    current_info = env._get_info()
    floor_val = env.floor
    direction_str = env.action_names[env.direction] if env.direction in env.action_names else "IDLE"
    calls_mask_val = env.calls_mask
    step_count_val = st.session_state.step_count
    
    if len(st.session_state.history) > 0:
        last_step = st.session_state.history[-1]
        action_str = last_step["action"]
        reward_val = last_step["reward"]
    else:
        action_str = "None"
        reward_val = 0.0
        
    total_reward_val = env.total_reward
    served_waiting_times = current_info["served_waiting_times"]
    invalid_action_count = current_info["invalid_action_count"]
    total_served_calls = current_info["total_served_calls"]
    total_generated_calls = current_info["total_generated_calls"]
    total_door_openings = current_info["total_door_openings"]
    incorrect_door_openings = current_info["incorrect_door_openings"]

wrong_rate = (incorrect_door_openings / total_door_openings) * 100.0 if total_door_openings > 0 else 0.0
avg_wait = np.mean(served_waiting_times) if served_waiting_times else 0.0

with col_left:
    st.subheader("Mô phỏng Thang máy")
    
    # Custom HTML animation
    step_limit_str = "100"
    
    # Define call state classes and texts for each floor
    calls_state = []
    for f in range(5):
        has_call = ((calls_mask_val >> f) & 1 == 1)
        calls_state.append({
            "class": "call-active" if has_call else "call-inactive",
            "text": "🚨 CALL" if has_call else "IDLE"
        })
        
    direction_arrow = "▲" if direction_str == "UP" else "▼" if direction_str == "DOWN" else "◀▶" if direction_str == "OPEN_DOOR" else "■"
    
    elevator_html = f"""<style>
@keyframes pulse-red-glow {{
0% {{ transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 75, 75, 0.6); }}
70% {{ transform: scale(1.02); box-shadow: 0 0 0 6px rgba(255, 75, 75, 0); }}
100% {{ transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 75, 75, 0); }}
}}
@keyframes pulse-neon {{
0% {{ box-shadow: 0 0 10px rgba(0, 219, 222, 0.5), inset 0 0 5px rgba(0, 219, 222, 0.3); }}
50% {{ box-shadow: 0 0 22px rgba(0, 219, 222, 0.8), inset 0 0 10px rgba(0, 219, 222, 0.5); }}
100% {{ box-shadow: 0 0 10px rgba(0, 219, 222, 0.5), inset 0 0 5px rgba(0, 219, 222, 0.3); }}
}}
.sim-panel {{
background-color: #0b0b0f;
border: 1px solid #1f1f28;
padding: 20px;
border-radius: 16px;
font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
color: white;
box-shadow: 0 10px 30px rgba(0,0,0,0.5);
}}
.sim-header {{
font-size: 13px;
margin-bottom: 20px;
border-bottom: 1px solid #1f1f28;
padding-bottom: 10px;
color: #727288;
display: flex;
justify-content: space-between;
}}
.sim-layout {{
display: flex;
position: relative;
height: 250px;
justify-content: space-between;
}}
.floors-column {{
display: flex;
flex-direction: column;
justify-content: space-between;
height: 100%;
width: 70px;
}}
.floor-row-label {{
height: 38px;
display: flex;
align-items: center;
font-weight: 700;
color: #8f8f9e;
font-size: 0.85rem;
}}
.shaft-column {{
position: relative;
width: 100px;
height: 100%;
background-color: #13131a;
border-radius: 10px;
border: 1.5px solid #1f1f28;
box-shadow: inset 0 0 10px rgba(0,0,0,0.8);
}}
.shaft-grid-lines {{
position: absolute;
top: 0;
left: 0;
right: 0;
bottom: 0;
display: flex;
flex-direction: column;
justify-content: space-between;
padding: 19px 0;
box-sizing: border-box;
pointer-events: none;
}}
.grid-line {{
border-bottom: 1px dashed #1f1f28;
width: 100%;
}}
.cabin-unit {{
position: absolute;
left: 5px;
right: 5px;
height: 38px;
border-radius: 8px;
background: linear-gradient(135deg, #00c6ff, #0072ff);
display: flex;
flex-direction: column;
align-items: center;
justify-content: center;
font-weight: bold;
color: white;
font-size: 0.75rem;
box-shadow: 0 0 15px rgba(0, 114, 255, 0.6);
transition: bottom 0.35s cubic-bezier(0.25, 1, 0.5, 1);
animation: pulse-neon 2s infinite;
z-index: 10;
}}
.cabin-icon {{
font-size: 0.9rem;
line-height: 1;
}}
.cabin-dir {{
font-size: 0.6rem;
opacity: 0.9;
margin-top: 2px;
}}
.calls-column {{
display: flex;
flex-direction: column;
justify-content: space-between;
height: 100%;
width: 100px;
}}
.call-btn-box {{
height: 38px;
display: flex;
align-items: center;
}}
.call-indicator-box {{
width: 100%;
text-align: center;
padding: 6px 0;
font-size: 10px;
font-weight: 800;
border-radius: 6px;
letter-spacing: 0.5px;
transition: all 0.3s ease;
}}
.call-active {{
background: linear-gradient(135deg, #FF4B4B, #FF2222);
color: white;
animation: pulse-red-glow 1.5s infinite;
}}
.call-inactive {{
background-color: #171721;
border: 1px solid #1f1f28;
color: #4b4b5c;
}}
</style>
<div class="sim-panel">
<div class="sim-header">
<div>Bước: <strong style="color:white;">{step_count_val}/{step_limit_str}</strong></div>
<div>Trạng thái: (Tầng=<strong style="color:#00c6ff;">{floor_val}</strong>, Hướng=<strong style="color:#fc00ff;">{direction_str}</strong>, Mask=<strong>{bin(calls_mask_val)[2:].zfill(5)}</strong>)</div>
</div>
<div class="sim-layout">
<div class="floors-column">
<div class="floor-row-label">TẦNG 4</div>
<div class="floor-row-label">TẦNG 3</div>
<div class="floor-row-label">TẦNG 2</div>
<div class="floor-row-label">TẦNG 1</div>
<div class="floor-row-label">TẦNG 0</div>
</div>
<div class="shaft-column">
<div class="shaft-grid-lines">
<div class="grid-line"></div>
<div class="grid-line"></div>
<div class="grid-line"></div>
<div class="grid-line"></div>
</div>
<div class="cabin-unit" style="bottom: {floor_val * 53}px;">
<div class="cabin-icon">🛗 CABIN</div>
<div class="cabin-dir">{direction_str} {direction_arrow}</div>
</div>
</div>
<div class="calls-column">
<div class="call-btn-box"><div class="call-indicator-box {calls_state[4]['class']}">{calls_state[4]['text']}</div></div>
<div class="call-btn-box"><div class="call-indicator-box {calls_state[3]['class']}">{calls_state[3]['text']}</div></div>
<div class="call-btn-box"><div class="call-indicator-box {calls_state[2]['class']}">{calls_state[2]['text']}</div></div>
<div class="call-btn-box"><div class="call-indicator-box {calls_state[1]['class']}">{calls_state[1]['text']}</div></div>
<div class="call-btn-box"><div class="call-indicator-box {calls_state[0]['class']}">{calls_state[0]['text']}</div></div>
</div>
</div>
</div>"""
    st.markdown(elevator_html, unsafe_allow_html=True)
    
    # Action history log
    if len(st.session_state.history) > 0 or is_replay:
        st.markdown(f"""
        **Hành động tại bước này**: `{action_str}`
        - Reward tức thời: `{reward_val:.1f}`
        - Tổng Reward lũy kế: `{total_reward_val:.1f}`
        """)
        
        # Detailed replay table
        with st.expander("📖 Chi tiết lịch sử chạy thử nghiệm (Replay Log)", expanded=False):
            history_df = pd.DataFrame(st.session_state.history)
            if not history_df.empty:
                cols_to_show = ["step", "floor", "direction", "action", "reward", "total_reward", "invalid_actions", "served"]
                rename_dict = {
                    "step": "Bước",
                    "floor": "Tầng thang",
                    "direction": "Hướng cabin",
                    "action": "Hành động chọn",
                    "reward": "Reward bước",
                    "total_reward": "Reward tích lũy",
                    "invalid_actions": "Số lần phạm biên",
                    "served": "Yêu cầu đã phục vụ"
                }
                history_df_filtered = history_df[cols_to_show].rename(columns=rename_dict)
                if is_replay:
                    def highlight_step(row):
                        return ['background-color: #3e2723; color: white' if row["Bước"] == replay_step else '' for _ in row]
                    st.dataframe(history_df_filtered.style.apply(highlight_step, axis=1), use_container_width=True)
                else:
                    st.dataframe(history_df_filtered, use_container_width=True)
    else:
        st.info("Nhấn 'Chạy' để khởi động mô phỏng hoặc 'Reset' để đặt lại.")

with col_right:
    st.subheader("Chỉ số hiệu năng thời gian thực")
    
    # Metric cards
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Số yêu cầu đã phục vụ</div>
            <div class="metric-val">{total_served_calls} / {total_generated_calls}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Thời gian chờ trung bình</div>
            <div class="metric-val">{avg_wait:.2f} bước</div>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Số hành động lỗi (vượt biên)</div>
            <div class="metric-val">{invalid_action_count}</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Tỉ lệ mở cửa sai</div>
            <div class="metric-val">{wrong_rate:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    # Live Q-values display
    if agent_option in ["Q-Learning", "SARSA", "Double Q-Learning"]:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div style="font-weight: bold; font-size: 1.1rem; border-bottom: 2px solid #FF4B4B; padding-bottom: 5px; margin-bottom: 10px;">Giá trị Q-values tại trạng thái hiện tại</div>', unsafe_allow_html=True)
        
        # Determine state to evaluate
        dir_map = {"UP": 0, "DOWN": 1, "IDLE": 2}
        cur_dir_int = dir_map.get(direction_str, 2)
        state_tuple = (floor_val, cur_dir_int, calls_mask_val)
        state_idx = env.state_encoder(state_tuple)
        q_vals = agent.q_table[state_idx]
        
        action_labels = ["⬆ UP (Lên)", "⬇ DOWN (Xuống)", "🚪 OPEN DOOR (Mở cửa)", "⏸ WAIT (Chờ)"]
        best_action = int(np.argmax(q_vals))
        
        q_col1, q_col2 = st.columns(2)
        for i, (name, val) in enumerate(zip(action_labels, q_vals)):
            highlight = "🏆 " if i == best_action else ""
            target_col = q_col1 if i % 2 == 0 else q_col2
            with target_col:
                st.metric(label=f"{highlight}{name}", value=f"{val:.3f}")

# ----------------- TABS FOR CHARTS AND POLICIES -----------------
st.markdown("<br><hr>", unsafe_allow_html=True)
tab_chart, tab_policy, tab_curves, tab_compare = st.tabs([
    "Biểu đồ thời gian chờ", 
    "Bảng & Heatmap Policy", 
    "Đường cong học tập", 
    "So sánh Agents"
])

with tab_chart:
    st.subheader("Thời gian chờ của từng cuộc gọi được phục vụ")
    w_times = served_waiting_times
    if len(w_times) > 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(1, len(w_times) + 1), w_times, color='#FF4B4B', alpha=0.8, edgecolor='black')
        ax.set_xlabel("Thứ tự cuộc gọi được phục vụ")
        ax.set_ylabel("Thời gian chờ (số bước)")
        ax.set_title("Waiting Time Live Chart")
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        st.pyplot(fig)
    else:
        st.info("Chưa có dữ liệu cuộc gọi nào được phục vụ.")

with tab_policy:
    st.subheader("Bản đồ quyết định của Agent (Policy Heatmap)")
    st.markdown("Đồ thị hiển thị hành động tối ưu được học bởi Q-Learning cho mỗi vị trí thang máy và vị trí gọi tầng đơn lẻ (IDLE).")
    
    heatmap_img_path = f"reports/figures/policy_heatmap_{pattern_option}.png"
    if not os.path.exists(heatmap_img_path):
        heatmap_img_path = "reports/figures/policy_heatmap_normal_calls.png"
        
    if os.path.exists(heatmap_img_path):
        st.image(heatmap_img_path, caption=f"Heatmap chính sách tối ưu (Tải từ {heatmap_img_path})")
    else:
        st.warning("Vui lòng chạy visualization/plots.py để tạo heatmap policy.")
        
    # Detail Policy Table (Numerical)
    if agent_option in ["Q-Learning", "SARSA", "Double Q-Learning"]:
        st.markdown("---")
        st.subheader("Bảng Policy chi tiết (Thang máy IDLE, 1 cuộc gọi duy nhất)")
        action_map = {0: "⬆ UP", 1: "⬇ DOWN", 2: "🚪 OPEN_DOOR", 3: "⏸ WAIT"}
        rows = []
        for floor in range(5):
            for call_floor in range(5):  # single call scenarios
                mask = 1 << call_floor
                state = (floor, 2, mask)  # direction=IDLE (2)
                idx = env.state_encoder(state)
                best = int(np.argmax(agent.q_table[idx]))
                rows.append({
                    "Tầng Thang Máy": floor,
                    "Tầng có Cuộc Gọi": call_floor,
                    "Hành động tối ưu": action_map[best]
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_curves:
    st.subheader("Đường cong học tập (Learning Curves)")
    st.markdown("So sánh quá trình học tập của các thuật toán RL dựa trên Reward và Waiting Time tích lũy.")
    
    curves_img_path = f"reports/figures/learning_curves_{pattern_option}.png"
    if os.path.exists(curves_img_path):
        st.image(curves_img_path, caption=f"Đường học của các thuật toán trong kịch bản {pattern_option.upper()}")
    else:
        st.warning(f"Vui lòng chạy visualization/plots.py để tạo đường học cho {pattern_option}.")

with tab_compare:
    st.subheader("Bảng so sánh hiệu năng các Agents")
    st.markdown(f"Kết quả đánh giá trung bình trên 10 seed kịch bản: **{pattern_option.upper()}** (Được tải từ file `evaluation_results.json`)")
    
    result_path = "experiments/results/evaluation_results.json"
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        
        pattern_data = eval_data.get(pattern_option, {})
        if pattern_data:
            rows = []
            for agent_name, metrics in pattern_data.items():
                rows.append({
                    "Agent": agent_name,
                    "Reward": f"{metrics['reward_mean']:.1f} ± {metrics['reward_std']:.1f}",
                    "Số cuộc gọi đã phục vụ": f"{metrics['served_mean']:.1f} ± {metrics['served_std']:.1f}",
                    "Tỉ lệ hoàn thành cuộc gọi": f"{metrics.get('completion_mean', 0.0):.1f}% ± {metrics.get('completion_std', 0.0):.1f}%",
                    "Thời gian chờ TB": f"{metrics['wait_mean']:.2f} ± {metrics['wait_std']:.2f}",
                    "Hành động lỗi (vượt biên)": f"{metrics['invalid_mean']:.1f} ± {metrics['invalid_std']:.1f}",
                    "Tỉ lệ mở cửa sai": f"{metrics['wrong_open_mean']:.1f}% ± {metrics['wrong_open_std']:.1f}%"
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("Không tìm thấy dữ liệu đánh giá cho kịch bản này.")
    else:
        st.warning("Vui lòng chạy `python experiments/evaluate.py` trước để tạo file `evaluation_results.json`.")

# Replay auto-advance trigger
if is_replay and len(st.session_state.history) > 0:
    if st.session_state.replay_step < len(st.session_state.history) - 1:
        st.session_state.replay_step += 1
        time.sleep(delay)
        st.rerun()
    else:
        st.session_state.replaying = False
        st.session_state.replay_step = 0
        st.rerun()
