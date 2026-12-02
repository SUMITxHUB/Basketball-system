import tempfile
import time
from pathlib import Path

import streamlit as st

from core import load_detector, track_video

CHECKPOINT = Path("models/checkpoint_best_ema.pth")
OUTPUT_DIR = Path("outputs")

# Set page config
st.set_page_config(
    page_title="NBA Player Tracker",
    page_icon="🏀",
    layout="wide"
)

# Main title and subtitle
st.title("🏀 NBA Player Tracker")
st.caption("Computer vision system that can detect, track, and recognize NBA players during a game")

# Custom CSS for centered tabs and larger font size
st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] {
    justify-content: center;
}
.stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
    font-size: 18px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the detection model...")
def get_detector(checkpoint: str | None, optimize: bool):
    """Loaded once and reused for every video (loading takes several seconds)."""
    return load_detector(checkpoint, optimize)


def analyze(video_bytes: bytes, suffix: str, conf: float, every: int, optimize: bool) -> dict:
    checkpoint = str(CHECKPOINT) if CHECKPOINT.exists() else None
    detector = get_detector(checkpoint, optimize)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(video_bytes)
        src = Path(f.name)
    dst = OUTPUT_DIR / f"tracked_{int(time.time())}.mp4"
    bar = st.progress(0.0, text="Tracking players...")
    try:
        t = time.perf_counter()
        stats = track_video(src, dst, detector, conf=conf, max_seconds=30, every=every,
                            progress=lambda p: bar.progress(min(p, 1.0), text=f"Tracking players... {p:.0%}"))
        stats["total_s"] = round(time.perf_counter() - t, 1)
    finally:
        src.unlink(missing_ok=True)
        bar.empty()
    stats["mode"], stats["output"] = detector[2], str(dst)
    return stats


# Create tabs with better styling
tab1, tab2 = st.tabs(["🎥 Upload & Analysis", "ℹ️ About"])

with tab1:
    # Center the content within the tab
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        # Upload section with styled container
        with st.container():
            st.header("📁 Upload Your Game Clip")
            st.write("Upload up to **30 seconds** of footage from the Knicks vs Celtics 2025 game.")
            
            uploaded_file = st.file_uploader(
                "Choose a video file",
                type=['mp4', 'avi', 'mov', 'mkv', 'wmv'],
                help="Upload a basketball video for analysis"
            )
            
            if uploaded_file is not None:
                # Display video details with better formatting
                st.success(f"✅ Video uploaded: {uploaded_file.name}")
                file_size_mb = uploaded_file.size / (1024 * 1024)
                st.write(f"📊 File size: {file_size_mb:.2f} MB")
                
                # Display the video
                st.video(uploaded_file)
                
                # Analysis section
                st.subheader("🔍 Video Analysis")
                if not CHECKPOINT.exists():
                    st.warning(f"Trained model not found at `{CHECKPOINT}`. "
                               "Using generic person detection instead (it also boxes referees and fans).")

                with st.expander("⚙️ Settings"):
                    conf = st.slider("Detection confidence", 0.2, 0.9, 0.5, 0.05,
                                     help="Higher = fewer false boxes, but may miss players")
                    every = st.select_slider(
                        "Run the detector on every Nth frame", options=[1, 2, 3, 4], value=2,
                        help="1 = most accurate. Higher = faster; boxes are held between detections")
                    optimize = False  # compiled predictor was slower on CPU in testing

                # Center the analyze button
                col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
                with col_btn2:
                    clicked = st.button("🚀 Analyze Video", type="primary", use_container_width=True)

                if clicked:
                    try:
                        st.session_state["result"] = analyze(
                            uploaded_file.getvalue(), Path(uploaded_file.name).suffix or ".mp4",
                            conf, every, optimize)
                        st.session_state["result_for"] = uploaded_file.file_id
                    except ValueError as e:  # unreadable video, or no players found
                        st.error(str(e))

                result = st.session_state.get("result")
                if result and st.session_state.get("result_for") == uploaded_file.file_id:
                    st.success(f"✅ Done in {result['total_s']}s — {result['mode']}")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Players tracked", result["track_ids"])
                    m2.metric("Made shots", "—" if result["made_shots"] is None else result["made_shots"])
                    m3.metric("Clip length", f"{result['clip_seconds']}s")
                    m4.metric("Frames", result["frames"])
                    video = Path(result["output"]).read_bytes()
                    st.video(video)
                    st.download_button("⬇️ Download tracked video", video,
                                       file_name="tracked.mp4", mime="video/mp4")
                    with st.expander("Details"):
                        st.json(result)
            else:
                st.info("📤 Please upload a video file to get started.")

with tab2:
    # Center the content within the About tab
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.header("ℹ️ About NBA Player Tracker")
        st.write("""
        This application demonstrates **computer vision for sports analytics** using advanced AI models 
        to analyze basketball gameplay footage.
        
        **Key Features:**
        - **Player Detection & Tracking**: Identifies and follows players throughout the game
        - **Jersey Number Recognition**: Reads player numbers using OCR technology
        - **Team Classification**: Distinguishes between teams based on jersey colors
        - **Ball Tracking**: Monitors basketball movement and trajectory
        - **Real-time Analytics**: Provides instant insights on player performance
        
        **Technology Stack:**
        - **RF-DETR**: State-of-the-art object detection for players, jersey numbers, and basketball objects
        - **SAM2**: Unified model for object segmentation and tracking across video frames
        - **SmolVLM2**: Compact vision-language model for OCR of jersey numbers
        - **ResNet**: Fine-tuned CNN for jersey number classification
        - **SigLIP**: Vision-language model for generating visual similarity embeddings
        - **K-means**: Clustering algorithm to separate players into teams based on embeddings
        
        Currently optimized for **Knicks vs Celtics 2025** broadcast footage.
        """)

# Enhanced sidebar
st.sidebar.title("🏀 NBA Player Tracker")
st.sidebar.markdown("""
**Computer Vision for Sports Analytics**

Using advanced AI models to:
- 🎯 Detect and track players
- 🔢 Recognize jersey numbers  
- 🎨 Cluster teams visually
- ⚡ Real-time analysis

Currently optimized for **Knicks vs Celtics 2025** footage.
""")

st.sidebar.divider()

st.sidebar.subheader("🤖 Model Information")
st.sidebar.write("""
**Running now**
- **Detection**: RF-DETR-Small, fine-tuned (test mAP@50 0.79)
- **Tracking**: ByteTrack

**Planned**
- SAM2 segmentation, SmolVLM2 / ResNet jersey numbers, SigLIP + K-means teams
""")

st.sidebar.divider()

st.sidebar.subheader("🔗 Links")
st.sidebar.markdown("[📁 GitHub Repository](https://github.com/SUMITxHUB/Basketball-system)")
st.sidebar.markdown("[📖 Documentation](https://github.com/SUMITxHUB/rf-detr)")

with st.sidebar.expander("❓ FAQ"):
    st.write("""
    **Q: What video formats are supported?**
    A: MP4, AVI, MOV, MKV, WMV
    
    **Q: What's the maximum file size?**
    A: 20MB recommended for best performance
    
    **Q: Can I analyze other games?**
    A: Currently optimized for Knicks vs Celtics 2025
    """)

# Footer
st.markdown("---")
st.caption(" NBA Player Tracker — Powered by RF-DETR, SAM2, SmolVLM2, ResNet, SigLIP & K-means. © 2025")
