import streamlit as st
import torch
import os
from model import MiniGPT
from tokenizer import FastBPETokenizer
from dataclasses import dataclass
from typing import Optional, List
import numpy as np

st.set_page_config(
    page_title="MiniGPT AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


@dataclass
class ModelConfig:
    vocab_size: int
    embed_dim: int
    num_heads: int
    num_layers: int
    max_seq_len: int


class MiniGPTClient:
    def __init__(self, model_path: str, tokenizer_path: str):
        self.device = "cpu"
        self.checkpoint = torch.load(
            model_path, map_location=self.device, weights_only=False
        )
        self.config = self.checkpoint["config"]
        self.vocab = self.checkpoint["vocab"]
        self.vocab_size = len(self.vocab)
        self.id_to_token = {v: k for k, v in self.vocab.items()}

        self.tokenizer = FastBPETokenizer()
        if os.path.exists(tokenizer_path):
            self.tokenizer.load(tokenizer_path)
            self.tokenizer.token_to_id = self.vocab
            self.tokenizer.id_to_token = self.id_to_token
        else:
            self.tokenizer.tokenizer.token_to_id = self.vocab
            self.tokenizer.token_to_id = self.vocab
            self.tokenizer.id_to_token = self.id_to_token

        self.model = MiniGPT(
            vocab_size=self.vocab_size,
            embed_dim=self.config["embed_dim"],
            num_heads=self.config["num_heads"],
            num_layers=self.config["num_layers"],
            max_seq_len=self.config["max_seq_len"],
        ).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()

    def encode_safe(self, text: str) -> List[int]:
        try:
            input_ids = self.tokenizer.encode(text)
            if not input_ids:
                input_ids = [self.vocab.get("<unk>", 0)]
            input_ids = [min(idx, self.vocab_size - 1) for idx in input_ids]
            input_ids = [max(idx, 0) for idx in input_ids]
            return input_ids
        except Exception:
            return [self.vocab.get("<unk>", 0)]

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.92,
        repetition_penalty: float = 1.1,
    ) -> str:
        input_ids = self.encode_safe(prompt)
        generated = torch.tensor([input_ids], dtype=torch.long)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self.model(generated)
                if logits.size(1) == 0:
                    break

                next_token_logits = logits[0, -1, :].clone()

                if repetition_penalty > 1.0:
                    for token_id in set(generated[0].tolist()):
                        if token_id < len(next_token_logits):
                            next_token_logits[token_id] /= repetition_penalty

                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature

                if top_p < 1.0 and top_p > 0.0:
                    sorted_logits, sorted_indices = torch.sort(
                        next_token_logits, descending=True
                    )
                    cumulative_probs = torch.cumsum(
                        torch.softmax(sorted_logits, dim=-1), dim=-1
                    )
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                        ..., :-1
                    ].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    mask = torch.ones_like(next_token_logits, dtype=torch.bool)
                    mask[indices_to_remove] = False
                    next_token_logits = next_token_logits * mask

                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

                end_token_id = self.vocab.get("<|end|>", None)
                if end_token_id is not None and next_token_id.item() == end_token_id:
                    break

                generated = torch.cat([generated, next_token_id.unsqueeze(0)], dim=1)

        return self.tokenizer.decode(generated[0].tolist())


@st.cache_resource
def load_models(models_root: str) -> dict:
    models = {}
    for root, dirs, files in os.walk(models_root):
        for file in files:
            if file.endswith(".pt"):
                folder = os.path.basename(root)
                model_path = os.path.join(root, file)
                tokenizer_path = os.path.join(root, "tokenizer.json")

                if not os.path.exists(tokenizer_path):
                    continue

                try:
                    checkpoint = torch.load(
                        model_path, map_location="cpu", weights_only=False
                    )
                    config = checkpoint.get("config", {})
                    models[f"{folder}/{file}"] = {
                        "model_path": model_path,
                        "tokenizer_path": tokenizer_path,
                        "config": config,
                        "epoch": checkpoint.get("epoch", 0),
                    }
                except Exception as e:
                    continue
    return models


def get_available_models() -> List[str]:
    models_root = "models_g2"
    if not os.path.exists(models_root):
        return []
    models = load_models(models_root)
    return list(models.keys())


# Modern CSS with glassmorphism and advanced animations
CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    * {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        background-attachment: fixed;
    }

    /* Animated mesh gradient background */
    .stApp::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: 
            radial-gradient(circle at 20% 50%, rgba(120, 119, 198, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(88, 86, 214, 0.3) 0%, transparent 50%),
            radial-gradient(circle at 40% 20%, rgba(139, 92, 246, 0.2) 0%, transparent 50%);
        animation: meshMove 20s ease infinite;
        pointer-events: none;
        z-index: 0;
    }

    @keyframes meshMove {
        0%, 100% { opacity: 0.5; }
        50% { opacity: 0.8; }
    }

    /* Main container positioning */
    .main > div {
        position: relative;
        z-index: 1;
    }

    /* Modern header with particle effect */
    .main-header {
        text-align: center;
        padding: 3rem 0 2rem 0;
        position: relative;
    }

    .main-header h1 {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #4facfe 75%, #00f2fe 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.75rem;
        letter-spacing: -0.03em;
        animation: gradientFlow 8s ease infinite;
        text-shadow: 0 0 80px rgba(102, 126, 234, 0.5);
    }

    @keyframes gradientFlow {
        0%, 100% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
    }

    .main-header p {
        color: rgba(255,255,255,0.7);
        font-size: 1.1rem;
        font-weight: 400;
        letter-spacing: 0.05em;
    }

    /* Glassmorphic chat container */
    .chat-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(30px) saturate(180%);
        border-radius: 28px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 
            0 8px 32px 0 rgba(31, 38, 135, 0.37),
            inset 0 1px 0 0 rgba(255, 255, 255, 0.1);
        max-height: 65vh;
        overflow-y: auto;
        padding: 1.5rem;
        margin: 2rem 0;
    }

    /* Custom scrollbar */
    .chat-container::-webkit-scrollbar {
        width: 8px;
    }

    .chat-container::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
    }

    .chat-container::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #667eea, #764ba2);
        border-radius: 10px;
    }

    /* Modern chat messages */
    .chat-message {
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-radius: 20px;
        animation: slideIn 0.4s cubic-bezier(0.25, 0.46, 0.45, 0.94);
        position: relative;
        overflow: hidden;
    }

    @keyframes slideIn {
        from { 
            opacity: 0; 
            transform: translateY(20px) scale(0.95);
        }
        to { 
            opacity: 1; 
            transform: translateY(0) scale(1);
        }
    }

    .chat-message.user {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
        border-left: 4px solid #667eea;
        margin-left: 2rem;
    }

    .chat-message.assistant {
        background: linear-gradient(135deg, rgba(74, 172, 254, 0.15) 0%, rgba(0, 242, 254, 0.15) 100%);
        border-left: 4px solid #4facfe;
        margin-right: 2rem;
    }

    .chat-message::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: linear-gradient(120deg, transparent 0%, rgba(255, 255, 255, 0.1) 50%, transparent 100%);
        transform: translateX(-100%);
        transition: transform 0.6s;
    }

    .chat-message:hover::before {
        transform: translateX(100%);
    }

    .avatar {
        width: 48px;
        height: 48px;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        margin-right: 1.25rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        position: relative;
    }

    .avatar.user {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }

    .avatar.assistant {
        background: linear-gradient(135deg, #4facfe, #00f2fe);
    }

    .message-content {
        flex: 1;
        color: rgba(255, 255, 255, 0.95);
        line-height: 1.7;
        font-size: 1rem;
        word-wrap: break-word;
    }

    /* Sidebar styling */
    .sidebar-section {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
    }

    .sidebar-section:hover {
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(255, 255, 255, 0.2);
        transform: translateY(-2px);
    }

    .sidebar-title {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: rgba(255, 255, 255, 0.6);
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Modern inputs */
    .stSelectbox > div > div,
    .stTextInput > div > div {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1.5px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 14px !important;
        backdrop-filter: blur(10px);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .stSelectbox > div > div:hover,
    .stTextInput > div > div:hover {
        border-color: rgba(102, 126, 234, 0.5) !important;
        background: rgba(255, 255, 255, 0.08) !important;
    }

    .stTextInput > div > div:focus-within {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        background: rgba(255, 255, 255, 0.08) !important;
    }

    /* Modern buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        border-radius: 14px;
        font-weight: 600;
        padding: 0.75rem 2rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.5);
    }

    .stButton > button:active {
        transform: translateY(0);
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }

    .metric-card::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.1) 0%, transparent 70%);
        opacity: 0;
        transition: opacity 0.3s;
    }

    .metric-card:hover {
        transform: translateY(-5px) scale(1.02);
        border-color: rgba(102, 126, 234, 0.4);
        box-shadow: 0 12px 35px rgba(102, 126, 234, 0.25);
    }

    .metric-card:hover::before {
        opacity: 1;
    }

    .metric-value {
        font-size: 2.25rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4facfe, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }

    .metric-label {
        font-size: 0.75rem;
        color: rgba(255, 255, 255, 0.6);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-weight: 600;
    }

    /* Status indicator */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.75rem 1.5rem;
        background: rgba(74, 172, 254, 0.1);
        border: 1px solid rgba(74, 172, 254, 0.3);
        border-radius: 100px;
        font-size: 0.85rem;
        color: #4facfe;
        font-weight: 600;
    }

    .status-dot {
        width: 10px;
        height: 10px;
        background: #4facfe;
        border-radius: 50%;
        animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
        box-shadow: 0 0 15px #4facfe;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(1.1); }
    }

    /* Welcome state */
    .welcome-container {
        text-align: center;
        padding: 4rem 2rem;
    }

    .welcome-icon {
        font-size: 5rem;
        animation: float 3s ease-in-out infinite;
        display: inline-block;
    }

    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-15px); }
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 2.5rem 0;
        color: rgba(255, 255, 255, 0.4);
        font-size: 0.9rem;
        margin-top: 3rem;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Sliders */
    .stSlider {
        padding: 1rem 0;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_model" not in st.session_state:
    st.session_state.current_model = None
if "model_client" not in st.session_state:
    st.session_state.model_client = None
if "pending_message" not in st.session_state:
    st.session_state.pending_message = ""


def clear_chat():
    st.session_state.chat_history = []


def display_chat_message(role: str, content: str):
    avatar = "👤" if role == "user" else "🤖"
    avatar_class = "user" if role == "user" else "assistant"

    st.markdown(
        f"""
    <div class="chat-message {role}">
        <div style="display: flex; align-items: flex-start;">
            <div class="avatar {avatar_class}">{avatar}</div>
            <div class="message-content">{content}</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def main():
    # Header
    st.markdown(
        """
    <div class="main-header">
        <h1>✨ MiniGPT AI</h1>
        <p>Next-Generation Conversational Intelligence</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-title">🤖 AI Model</div>', unsafe_allow_html=True
        )

        models = get_available_models()

        if not models:
            st.markdown(
                """
            <div class="welcome-container">
                <div style="font-size: 3.5rem; margin-bottom: 1rem;">📁</div>
                <p style="color: rgba(255,255,255,0.8); font-size: 1.1rem; font-weight: 600;">No models found</p>
                <p style="color: rgba(255,255,255,0.5); margin-top: 0.5rem;">Train a model to get started</p>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)
            st.stop()

        selected_model = st.selectbox(
            "Choose Model", 
            models, 
            index=0,
            label_visibility="collapsed"
        )

        if selected_model and selected_model != st.session_state.current_model:
            with st.spinner("🚀 Loading AI model..."):
                model_info = load_models("models_g2")[selected_model]
                try:
                    st.session_state.model_client = MiniGPTClient(
                        model_info["model_path"], model_info["tokenizer_path"]
                    )
                    st.session_state.current_model = selected_model
                    st.session_state.chat_history = []
                    st.success("✅ Model loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Failed to load model: {e}")
                    st.stop()

        st.markdown('</div>', unsafe_allow_html=True)

        # Architecture section
        if selected_model:
            st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
            st.markdown(
                '<div class="sidebar-title">📊 Architecture</div>', unsafe_allow_html=True
            )

            model_info = load_models("models_g2")[selected_model]
            config = model_info["config"]

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{config.get("num_layers", "?")}</div>
                    <div class="metric-label">Layers</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{config.get("embed_dim", "?")}</div>
                    <div class="metric-label">Dimension</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            col3, col4 = st.columns(2)
            with col3:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{config.get("num_heads", "?")}</div>
                    <div class="metric-label">Heads</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            with col4:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{model_info.get("epoch", 0)}</div>
                    <div class="metric-label">Epochs</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)

        # Generation parameters
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-title">⚙️ Generation Settings</div>',
            unsafe_allow_html=True,
        )

        temperature = st.slider(
            "🌡️ Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.8,
            step=0.1,
            help="Higher = more creative, Lower = more focused",
        )

        max_new_tokens = st.slider(
            "📏 Max Tokens", 
            min_value=10, 
            max_value=500, 
            value=150, 
            step=10
        )

        top_p = st.slider(
            "🎯 Top-p",
            min_value=0.1,
            max_value=1.0,
            value=0.92,
            step=0.01,
            help="Nucleus sampling threshold",
        )

        repetition_penalty = st.slider(
            "🔁 Repetition Penalty",
            min_value=1.0,
            max_value=2.0,
            value=1.1,
            step=0.05,
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Controls
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        if st.button("🔄 Clear Chat", use_container_width=True):
            clear_chat()
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

        # Status
        st.markdown(
            f"""
        <div class="status-indicator" style="width: 100%; justify-content: center; margin-top: 1rem;">
            <div class="status-dot"></div>
            System Online
        </div>
        """,
            unsafe_allow_html=True,
        )

    # Main chat area
    col_main, col_sidebar = st.columns([3, 1])

    with col_main:
        # Chat display
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)

        if not st.session_state.chat_history:
            st.markdown(
                """
            <div class="welcome-container">
                <div class="welcome-icon">🤖</div>
                <p style="font-size: 1.5rem; color: rgba(255,255,255,0.9); font-weight: 700; margin-top: 1rem;">Welcome to MiniGPT AI</p>
                <p style="font-size: 1rem; color: rgba(255,255,255,0.6); margin-top: 0.75rem;">Start a conversation or try a quick prompt →</p>
            </div>
            """,
                unsafe_allow_html=True,
            )
        else:
            for message in st.session_state.chat_history:
                display_chat_message(message["role"], message["content"])

        st.markdown("</div>", unsafe_allow_html=True)

        # Input area
        st.markdown("<div style='margin-top: 1.5rem;'>", unsafe_allow_html=True)
        
        col_input, col_send = st.columns([5, 1])
        
        with col_input:
            user_input = st.text_input(
                "Message",
                placeholder="💭 Type your message here...",
                label_visibility="collapsed",
                key="user_input_field",
            )
        
        with col_send:
            send_clicked = st.button("Send ➤", use_container_width=True, type="primary")
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Quick prompts sidebar
    with col_sidebar:
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-title">💡 Quick Prompts</div>', unsafe_allow_html=True
        )

        prompts = [
            ("🚀 AI Overview", "Tell me about artificial intelligence"),
            ("🧠 Machine Learning", "Explain machine learning"),
            ("📖 Write Story", "Write a creative short story"),
            ("💻 Code Example", "Show me a Python example"),
            ("🎨 Creative Ideas", "Give me creative project ideas"),
        ]

        for label, prompt in prompts:
            if st.button(label, key=f"quick_{prompt}", use_container_width=True):
                st.session_state.pending_message = prompt
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

        # Stats
        if st.session_state.chat_history:
            st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
            st.markdown(
                '<div class="sidebar-title">📈 Session Stats</div>', unsafe_allow_html=True
            )
            
            user_count = sum(1 for m in st.session_state.chat_history if m["role"] == "user")
            ai_count = sum(1 for m in st.session_state.chat_history if m["role"] == "assistant")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{user_count + ai_count}</div>
                    <div class="metric-label">Messages</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-value">{user_count}</div>
                    <div class="metric-label">Exchanges</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)

    # Handle message sending
    message_to_send = st.session_state.pending_message or (user_input if send_clicked else None)
    
    if message_to_send and message_to_send.strip():
        # Clear pending message
        st.session_state.pending_message = ""
        
        # Add user message
        st.session_state.chat_history.append({
            "role": "user", 
            "content": message_to_send.strip()
        })

        # Generate AI response
        if st.session_state.model_client:
            with st.spinner("✨ Generating response..."):
                try:
                    response = st.session_state.model_client.generate(
                        prompt=message_to_send.strip(),
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    )

                    st.session_state.chat_history.append({
                        "role": "assistant", 
                        "content": response
                    })
                except Exception as e:
                    st.error(f"❌ Generation error: {str(e)}")
        else:
            st.error("⚠️ Please select a model first!")

        st.rerun()

    # Footer
    st.markdown(
        """
    <div class="footer">
        <p>✨ Powered by <strong>MiniGPT</strong> | Built with passion for AI innovation</p>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()