import streamlit as st
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import pickle
import time
import locale
import os
import re
from datetime import datetime
import psutil
import GPUtil

def get_system_resources():
    # Get CPU usage
    cpu_usage = psutil.cpu_percent(interval=1)
    # Get memory usage
    memory = psutil.virtual_memory()
    memory_usage = memory.percent
    # Get GPU usage
    gpus = GPUtil.getGPUs()
    gpu_info = []
    for gpu in gpus:
        gpu_info.append({
            "name": gpu.name,
            "load": gpu.load * 100,
            "memory_free": gpu.memoryFree,
            "memory_used": gpu.memoryUsed,
            "memory_total": gpu.memoryTotal,
            "temperature": gpu.temperature
        })
    return cpu_usage, memory_usage, gpu_info


def build_model(model_name, n_estimators, max_depth, c_value, n_neighbors):
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000)
    if model_name == "SVM":
        return SVC(C=c_value, probability=True)
    return KNeighborsClassifier(n_neighbors=n_neighbors)


def train_with_realtime_chart(
    X_train,
    y_train,
    X_test,
    y_test,
    model_name,
    n_estimators,
    max_depth,
    c_value,
    n_neighbors,
    language,
):
    steps = 10
    progress_bar = st.progress(0, text="Training in progress..." if language == "English" else "Đang huấn luyện...")
    status_placeholder = st.empty()
    chart_placeholder = st.empty()

    history = {"Step": [], "Train Accuracy": [], "Validation Accuracy": []}
    idx = np.random.permutation(len(X_train))
    X_train_shuffled = X_train[idx]
    y_train_shuffled = y_train[idx]
    fractions = np.linspace(0.1, 1.0, steps)

    start_time = time.time()
    final_model = None

    for step, frac in enumerate(fractions, start=1):
        subset_size = max(2, int(len(X_train_shuffled) * frac))
        X_subset = X_train_shuffled[:subset_size]
        y_subset = y_train_shuffled[:subset_size]

        model = build_model(model_name, n_estimators, max_depth, c_value, n_neighbors)
        model.fit(X_subset, y_subset)
        final_model = model

        train_acc = accuracy_score(y_subset, model.predict(X_subset))
        val_acc = accuracy_score(y_test, model.predict(X_test))

        history["Step"].append(step)
        history["Train Accuracy"].append(train_acc)
        history["Validation Accuracy"].append(val_acc)

        chart_df = pd.DataFrame(history).set_index("Step")
        chart_placeholder.line_chart(chart_df)

        progress_bar.progress(
            int((step / steps) * 100),
            text=(
                f"Training progress: {int((step / steps) * 100)}%"
                if language == "English"
                else f"Tiến trình huấn luyện: {int((step / steps) * 100)}%"
            ),
        )
        status_placeholder.caption(
            (
                f"Step {step}/{steps} | Samples: {subset_size} | Validation Accuracy: {val_acc * 100:.2f}%"
                if language == "English"
                else f"Bước {step}/{steps} | Số mẫu: {subset_size} | Độ chính xác kiểm tra: {val_acc * 100:.2f}%"
            )
        )

    training_time = time.time() - start_time
    return final_model, training_time


def save_trained_model(model, model_name, dataset_name):
    os.makedirs("saved_models", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name.strip().lower())
    safe_dataset_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name.strip().lower())
    file_name = f"{safe_model_name}_{safe_dataset_name}_{timestamp}.pkl"
    model_path = os.path.join("saved_models", file_name)
    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)
    return model_path


def get_saved_models():
    if not os.path.exists("saved_models"):
        return []
    files = [file_name for file_name in os.listdir("saved_models") if file_name.endswith(".pkl")]
    return sorted(files, reverse=True)


def render_saved_models(container, language):
    with container.container():
        st.subheader("Saved Models" if language == "English" else "Model Đã Lưu")
        saved_models = get_saved_models()
        if not saved_models:
            st.caption("No saved models yet." if language == "English" else "Chưa có model nào được lưu.")
            return

        for model_file in saved_models[:12]:
            st.markdown(f"- {model_file}")


def initialize_llm_state():
    if "llm_metrics_history" not in st.session_state:
        st.session_state.llm_metrics_history = {
            "Step": [],
            "Latency (ms)": [],
            "TTFT (ms)": [],
            "Tokens/s": [],
            "Cost ($)": [],
        }


def get_llm_catalog():
    return {
        "Claude 3.7 Sonnet": {
            "provider": "Anthropic",
            "context_window": 200000,
            "max_output_tokens": 8192,
            "tool_calling": True,
            "multimodal": True,
            "input_cost_per_1k": 0.003,
            "output_cost_per_1k": 0.015,
        },
        "GPT-5.3-Codex": {
            "provider": "OpenAI",
            "context_window": 128000,
            "max_output_tokens": 8192,
            "tool_calling": True,
            "multimodal": True,
            "input_cost_per_1k": 0.005,
            "output_cost_per_1k": 0.015,
        },
    }


def simulate_llm_metrics(catalog_item):
    input_tokens = int(np.random.normal(loc=1400, scale=200))
    output_tokens = int(np.random.normal(loc=650, scale=120))
    input_tokens = max(200, input_tokens)
    output_tokens = max(80, output_tokens)

    latency_ms = float(np.random.normal(loc=1300, scale=180))
    ttft_ms = float(np.random.normal(loc=270, scale=45))
    tokens_per_sec = float(np.random.normal(loc=32, scale=4))
    success_rate = float(np.clip(np.random.normal(loc=97.5, scale=1.2), 90.0, 99.9))
    error_rate = max(0.1, 100.0 - success_rate)

    total_cost = (
        (input_tokens / 1000.0) * catalog_item["input_cost_per_1k"]
        + (output_tokens / 1000.0) * catalog_item["output_cost_per_1k"]
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_ms": round(max(200.0, latency_ms), 2),
        "ttft_ms": round(max(80.0, ttft_ms), 2),
        "tokens_per_sec": round(max(8.0, tokens_per_sec), 2),
        "success_rate": round(success_rate, 2),
        "error_rate": round(error_rate, 2),
        "total_cost": round(total_cost, 5),
    }


def update_llm_history(metrics):
    history = st.session_state.llm_metrics_history
    step = len(history["Step"]) + 1
    history["Step"].append(step)
    history["Latency (ms)"].append(metrics["latency_ms"])
    history["TTFT (ms)"].append(metrics["ttft_ms"])
    history["Tokens/s"].append(metrics["tokens_per_sec"])
    history["Cost ($)"].append(metrics["total_cost"])

    max_points = 25
    if len(history["Step"]) > max_points:
        for key in history:
            history[key] = history[key][-max_points:]


def render_llm_metrics_panel(language):
    initialize_llm_state()
    catalog = get_llm_catalog()
    llm_model_name = st.selectbox(
        "LLM Model" if language == "English" else "Mô Hình LLM",
        list(catalog.keys()),
        key="llm_model_selector",
    )
    model_info = catalog[llm_model_name]

    metrics = simulate_llm_metrics(model_info)
    update_llm_history(metrics)

    st.subheader("LLM Overview" if language == "English" else "Tổng Quan LLM")
    info1, info2, info3 = st.columns(3)
    info1.metric("Provider", model_info["provider"])
    info2.metric("Context Window", f"{model_info['context_window']:,}")
    info3.metric("Max Output Tokens", f"{model_info['max_output_tokens']:,}")

    cap1, cap2 = st.columns(2)
    cap1.metric("Tool Calling", "Yes" if model_info["tool_calling"] else "No")
    cap2.metric("Multimodal", "Yes" if model_info["multimodal"] else "No")

    st.subheader("Live Request Metrics" if language == "English" else "Chỉ Số Request Thời Gian Thực")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latency (ms)", f"{metrics['latency_ms']:.2f}")
    m2.metric("TTFT (ms)", f"{metrics['ttft_ms']:.2f}")
    m3.metric("Tokens/s", f"{metrics['tokens_per_sec']:.2f}")
    m4.metric("Cost / request ($)", f"{metrics['total_cost']:.5f}")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Input Tokens", f"{metrics['input_tokens']:,}")
    t2.metric("Output Tokens", f"{metrics['output_tokens']:,}")
    t3.metric("Total Tokens", f"{metrics['total_tokens']:,}")
    t4.metric("Success Rate (%)", f"{metrics['success_rate']:.2f}")

    st.caption(
        (
            f"Error Rate: {metrics['error_rate']:.2f}%"
            if language == "English"
            else f"Tỷ lệ lỗi: {metrics['error_rate']:.2f}%"
        )
    )

    history_df = pd.DataFrame(st.session_state.llm_metrics_history).set_index("Step")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.line_chart(history_df[["Latency (ms)", "TTFT (ms)"]])
    with chart_right:
        st.line_chart(history_df[["Tokens/s", "Cost ($)"]])

    st.caption(
        "Metrics are simulated for dashboard preview."
        if language == "English"
        else "Các chỉ số đang mô phỏng để xem trước dashboard."
    )

def train_ai_model():
    st.set_page_config(layout="wide", page_title="AI Training Dashboard")

    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 0.9rem;
                padding-bottom: 1.2rem;
            }
            h1, h2, h3 {
                margin-top: 0.15rem;
                margin-bottom: 0.5rem;
            }
            div[data-testid="stMetric"] {
                background: var(--secondary-background-color);
                border: 1px solid rgba(120, 120, 120, 0.25);
                border-radius: 10px;
                padding: 0.4rem 0.8rem;
            }
            div[data-testid="stMetricLabel"] p {
                font-size: 0.9rem;
                color: var(--text-color);
            }
            div[data-testid="stMetricValue"] {
                color: var(--text-color);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Language selection
    language = st.sidebar.selectbox("Select Language", ["English", "Tiếng Việt"])
    if language == "Tiếng Việt":
        st.title("Bảng Điều Khiển Huấn Luyện AI")
    else:
        st.title("AI Training Dashboard")

    _, saved_models_column = st.columns([4, 1], gap="large")
    with saved_models_column:
        saved_models_placeholder = st.empty()
        render_saved_models(saved_models_placeholder, language)

    # Sidebar for parameters
    with st.sidebar:
        st.header("Configuration" if language == "English" else "Cấu Hình")
        dataset_name = st.selectbox("Select Dataset" if language == "English" else "Chọn Tập Dữ Liệu", ["Iris", "Wine", "Breast Cancer", "Upload CSV"])
        test_size = st.slider("Test Size (percentage)" if language == "English" else "Tỷ Lệ Kiểm Tra (%)", 10, 50, 20) / 100
        model_name = st.selectbox("Select Model" if language == "English" else "Chọn Mô Hình", ["Random Forest", "Logistic Regression", "SVM", "KNN"])
        n_estimators = st.slider("Number of Trees (Random Forest)" if language == "English" else "Số Cây (Random Forest)", 10, 100, 50)
        max_depth = st.slider("Max Depth (Random Forest)" if language == "English" else "Độ Sâu Tối Đa (Random Forest)", 1, 20, 10)
        c_value = st.slider("C (SVM)" if language == "English" else "Tham Số C (SVM)", 0.1, 10.0, 1.0)
        n_neighbors = st.slider("Number of Neighbors (KNN)" if language == "English" else "Số Láng Giềng (KNN)", 1, 15, 5)
        upload_file = st.file_uploader("Upload CSV" if language == "English" else "Tải Lên CSV", type=["csv"])

    # Display system resources
    st.subheader("System Resources" if language == "English" else "Tài Nguyên Hệ Thống")
    cpu_usage, memory_usage, gpu_info = get_system_resources()

    r1, r2, r3 = st.columns(3)
    with r1:
        st.metric(label="CPU Usage (%)" if language == "English" else "Sử Dụng CPU (%)", value=f"{cpu_usage:.2f}%")
    with r2:
        st.metric(label="Memory Usage (%)" if language == "English" else "Sử Dụng Bộ Nhớ (%)", value=f"{memory_usage:.2f}%")
    with r3:
        st.metric(label="GPU Count" if language == "English" else "Số GPU", value=str(len(gpu_info)))

    if gpu_info:
        with st.expander("GPU Details" if language == "English" else "Chi Tiết GPU", expanded=False):
            for i, gpu in enumerate(gpu_info):
                st.markdown(f"**GPU {i + 1}: {gpu['name']}**")
                g1, g2, g3, g4 = st.columns(4)
                g1.metric(label="Load (%)" if language == "English" else "Tải (%)", value=f"{gpu['load']:.2f}%")
                g2.metric(label="Used (MB)" if language == "English" else "Đã Dùng (MB)", value=f"{gpu['memory_used']:.2f}")
                g3.metric(label="Free (MB)" if language == "English" else "Còn Trống (MB)", value=f"{gpu['memory_free']:.2f}")
                g4.metric(label="Temp (°C)" if language == "English" else "Nhiệt (°C)", value=f"{gpu['temperature']:.2f}")
    else:
        st.write("No GPU detected" if language == "English" else "Không phát hiện GPU")

    # Load dataset
    if dataset_name == "Iris":
        data = load_iris()
        X, y = data.data, data.target
        feature_names = data.feature_names
        target_names = data.target_names
    elif dataset_name == "Wine":
        data = load_wine()
        X, y = data.data, data.target
        feature_names = data.feature_names
        target_names = data.target_names
    elif dataset_name == "Breast Cancer":
        data = load_breast_cancer()
        X, y = data.data, data.target
        feature_names = data.feature_names
        target_names = data.target_names
    elif dataset_name == "Upload CSV" and upload_file is not None:
        df = pd.read_csv(upload_file)
        if df.select_dtypes(include=['object']).shape[1] > 0:
            st.warning("Encoding categorical data..." if language == "English" else "Đang mã hóa dữ liệu dạng chuỗi...")
            label_encoders = {}
            for col in df.select_dtypes(include=['object']).columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                label_encoders[col] = le
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        feature_names = df.columns[:-1]
        target_names = np.unique(y)
    else:
        st.error("Please select a dataset or upload a CSV file." if language == "English" else "Vui lòng chọn tập dữ liệu hoặc tải lên file CSV.")
        return

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Train model with real-time chart
    st.header("Model Training" if language == "English" else "Huấn Luyện Mô Hình")
    st.subheader("Real-time Training Progress" if language == "English" else "Tiến Trình Huấn Luyện Thời Gian Thực")
    model, training_time = train_with_realtime_chart(
        X_train,
        y_train,
        X_test,
        y_test,
        model_name,
        n_estimators,
        max_depth,
        c_value,
        n_neighbors,
        language,
    )

    # Save model
    saved_model_path = save_trained_model(model, model_name, dataset_name)
    render_saved_models(saved_models_placeholder, language)

    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    tab_data, tab_result, tab_samples, tab_llm = st.tabs([
        "Dataset" if language == "English" else "Dữ Liệu",
        "Training Results" if language == "English" else "Kết Quả Huấn Luyện",
        "Sample Predictions" if language == "English" else "Dự Đoán Mẫu",
        "LLM Metrics" if language == "English" else "Chỉ Số LLM",
    ])

    with tab_data:
        st.subheader("Dataset Information" if language == "English" else "Thông Tin Tập Dữ Liệu")
        d1, d2 = st.columns([3, 2])
        with d1:
            st.write("**Features:**" if language == "English" else "**Đặc Trưng:**", feature_names)
        with d2:
            st.write("**Target Classes:**" if language == "English" else "**Các Lớp Mục Tiêu:**", target_names)

    with tab_result:
        perf1, perf2, perf3 = st.columns(3)
        perf1.metric(label="Accuracy" if language == "English" else "Độ Chính Xác", value=f"{accuracy * 100:.2f}%")
        perf2.metric(label="Training Time (s)" if language == "English" else "Thời Gian Huấn Luyện (giây)", value=f"{training_time:.2f}")
        perf3.metric(label="Test Samples" if language == "English" else "Số Mẫu Test", value=str(len(X_test)))
        st.caption(
            (
                f"Model saved at: {saved_model_path}"
                if language == "English"
                else f"Model đã lưu tại: {saved_model_path}"
            )
        )

        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("Confusion Matrix" if language == "English" else "Ma Trận Nhầm Lẫn")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
            ax.set_xlabel("Predicted" if language == "English" else "Dự Đoán")
            ax.set_ylabel("Actual" if language == "English" else "Thực Tế")
            st.pyplot(fig)

        with col2:
            st.subheader("Classification Report" if language == "English" else "Báo Cáo Phân Loại")
            report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
            st.json(report)

        if hasattr(model, "predict_proba") and len(np.unique(y_test)) == 2:
            st.subheader("ROC Curve" if language == "English" else "Đường Cong ROC")
            y_prob = model.predict_proba(X_test)
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1], pos_label=1)
            roc_auc = auc(fpr, tpr)
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
            ax.plot([0, 1], [0, 1], "k--")
            ax.set_xlabel("False Positive Rate" if language == "English" else "Tỷ Lệ Dương Tính Giả")
            ax.set_ylabel("True Positive Rate" if language == "English" else "Tỷ Lệ Dương Tính Thật")
            ax.legend(loc="lower right")
            st.pyplot(fig)

    with tab_samples:
        st.subheader("Sample Test Outputs" if language == "English" else "Kết Quả Kiểm Tra Mẫu")
        sample_indices = np.random.choice(len(X_test), min(len(X_test), 5), replace=False)
        sample_table = pd.DataFrame(
            {
                "Predicted" if language == "English" else "Dự Đoán": [target_names[y_pred[idx]] for idx in sample_indices],
                "Actual" if language == "English" else "Thực Tế": [target_names[y_test[idx]] for idx in sample_indices],
            }
        )
        st.dataframe(sample_table, use_container_width=True)

    with tab_llm:
        render_llm_metrics_panel(language)

if __name__ == "__main__":
    train_ai_model()