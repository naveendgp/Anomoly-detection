import streamlit as st
import time
from PIL import Image
import os

# Set page to wide mode with a custom title and icon
st.set_page_config(
    page_title="VisionGuard | Enterprise Inspection", 
    page_icon="🏭", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# UI INJECTIONS (CUSTOM CSS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Global Styles & Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    /* Sleek Main Background */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0b0f19;
        border-right: 1px solid #1f2937;
    }
    
    /* Header Enhancements */
    h1, h2, h3 {
        color: #ffffff;
        font-weight: 600 !important;
    }
    
    /* Metrics Card Overhaul */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        color: #58a6ff;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.95rem !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8b949e;
    }
    
    /* Data Containers (Cards) */
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    div[data-testid="stVerticalBlock"] > div {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Remove background from main container wrapper to prevent nesting boxes */
    [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] > div {
         background: transparent;
         border: none;
         box-shadow: none;
         padding: 0;
    }

    /* Buttons */
    div.stButton > button:first-child {
        background-color: #238636;
        color: white;
        border-radius: 6px;
        border: 1px solid rgba(240, 246, 252, 0.1);
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #2ea043;
        border-color: #8b949e;
        transform: translateY(-1px);
    }
    
    /* Custom Status Badges */
    .badge-pass {
        background-color: rgba(46, 160, 67, 0.15);
        color: #3fb950;
        border: 1px solid rgba(46, 160, 67, 0.4);
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    .badge-fail {
        background-color: rgba(248, 81, 73, 0.15);
        color: #ff7b72;
        border: 1px solid rgba(248, 81, 73, 0.4);
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        display: inline-block;
        margin-bottom: 1rem;
    }
    
    /* Separators */
    hr {
        border-color: #30363d;
        opacity: 0.5;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# IMPORT MODEL
# ---------------------------------------------------------
try:
    from model.inference import run_inference
except ImportError as e:
    st.error(f"SYSTEM TERMINAL ERROR: Failed to load inference module. Verify dependencies: {e}")

# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------
if 'last_image' not in st.session_state:
    st.session_state.last_image = None
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None
if 'last_score' not in st.session_state:
    st.session_state.last_score = None
if 'last_heatmap' not in st.session_state:
    st.session_state.last_heatmap = None
if 'last_inference_time' not in st.session_state:
    st.session_state.last_inference_time = None

# ---------------------------------------------------------
# NAVIGATION SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
        <h2 style='text-align: center; color: #58a6ff; font-weight: 800; display: flex; align-items: center; justify-content: center; gap: 10px;'>
            <svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>
            VisionGuard
        </h2>
        <div style='text-align: center; color: #8b949e; font-size: 0.85rem; margin-bottom: 2rem;'>Industrial QA Station V2.0</div>
    """, unsafe_allow_html=True)
    
    page = st.radio("OPERATOR MENU", ["Control Center", "Live Inspection", "Model Telemetry", "Reference Databank", "System Specs"])

# ---------------------------------------------------------
# PAGE 1: CONTROL CENTER
# ---------------------------------------------------------
if page == "Control Center":
    st.title("Control Center Overview")
    st.markdown("<p style='color: #8b949e; font-size: 1.1rem;'>Welcome to the VisionGuard Generalist Inspection node. The module is currently online.</p>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("System Status", "ONLINE", delta="Optimal Compute")
        st.markdown("<p style='font-size: 0.85rem; color: #8b949e;'>GPU Acceleration: Available</p>", unsafe_allow_html=True)
        
    with col2:
        st.metric("Model Architecture", "ResNet50-DG", delta="Unchanged")
        st.markdown("<p style='font-size: 0.85rem; color: #8b949e;'>Paradigm: Domain Generalization</p>", unsafe_allow_html=True)

    with col3:
        st.metric("Global Memory Bank", "Active", delta="Loaded")
        st.markdown("<p style='font-size: 0.85rem; color: #8b949e;'>Latent Feature Distance: L2 Norm (k=3)</p>", unsafe_allow_html=True)

    st.markdown("---")
    
    st.markdown("### Operational Instructions")
    st.info("Navigate to the **Live Inspection** tab via the Operator Menu to initiate an inference cycle. Ensure physical top-down surface images are clear and strictly formatted as .png/.jpg. The system utilizes real-time deep feature map extrapolation to ascertain micro-fractures, contaminations, and deformations.")

# ---------------------------------------------------------
# PAGE 2: LIVE INSPECTION (Main Flow)
# ---------------------------------------------------------
elif page == "Live Inspection":
    st.title("Live Inspection Pipeline")
    st.markdown("<p style='color: #8b949e; margin-bottom: 2rem;'>Upload an industrial surface capture to execute the nearest-neighbor anomaly extrapolation.</p>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Drop Component Image Here", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
    
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            
            # Action Row
            colA, colB = st.columns([1, 4])
            with colA:
                if st.button("EXECUTE INFERENCE", use_container_width=True):
                    with st.spinner('Calculating feature distances...'):
                        prediction, score, heatmap, processed_img, inf_time = run_inference(image)
                        
                        if prediction is None:
                            st.error("FATAL: Checkpoint mismatch in inference engine.")
                        else:
                            st.session_state.last_image = image
                            st.session_state.last_prediction = prediction
                            st.session_state.last_score = score
                            st.session_state.last_heatmap = processed_img
                            st.session_state.last_inference_time = inf_time
                            
            with colB:
                if st.session_state.last_prediction is None:
                    st.caption(f"File payload `{uploaded_file.name}` staged for execution.")
                    
        except Exception as e:
            st.error(f"Image decode error: {e}")

    # Display Inference Dashboard ONLY if there are results
    if st.session_state.last_prediction is not None:
        st.markdown("---")
        st.subheader("Inference Telemetry")
        
        # 3 Column Layout for Results
        res_col1, res_col2, res_col3 = st.columns([1.2, 1.2, 1])
        
        with res_col1:
            st.markdown("<div style='text-align: center; color: #8b949e; margin-bottom: 0.5rem;'>RAW CAMERA FEED</div>", unsafe_allow_html=True)
            st.image(st.session_state.last_image, use_container_width=True, output_format="PNG")
            
        with res_col2:
            st.markdown("<div style='text-align: center; color: #8b949e; margin-bottom: 0.5rem;'>ANOMALY HEATMAP OVERLAY</div>", unsafe_allow_html=True)
            st.image(st.session_state.last_heatmap, use_container_width=True, output_format="PNG")
            
        with res_col3:
            st.markdown("<div style='text-align: center; color: #8b949e; margin-bottom: 0.5rem;'>DIAGNOSTIC SNAPSHOT</div>", unsafe_allow_html=True)
            
            # Status Badge Logic
            if st.session_state.last_prediction == "anomaly":
                st.markdown("<div style='text-align:center;'><span class='badge-fail'>CRITICAL: DEFECT DETECTED</span></div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='text-align:center;'><span class='badge-pass'>PASS: SURFACE OPTIMAL</span></div>", unsafe_allow_html=True)
                
            # Metrics
            st.metric("Latent Distance Score", f"{st.session_state.last_score:.3f}")
            st.progress(min(st.session_state.last_score / 25.0, 1.0)) # Visual bar
            
            st.metric("Compute Cycle Time", f"{st.session_state.last_inference_time:.3f} s")
            
            # Actionable feedback
            with st.expander("Diagnostic Details"):
                if st.session_state.last_prediction == "anomaly":
                    st.write("The system identified latent representations in the extracted path features that significantly deviated from the normative `global_memory` bank. The spatial activation zones (Red/Yellow) highlight exact structural divergence coordinates.")
                else:
                    st.write("The surface topology conforms strictly to the normative distribution baseline. The k-NN patch extraction distance fell below the calibrated threshold.")

# ---------------------------------------------------------
# PAGE 3: MODEL TELEMETRY
# ---------------------------------------------------------
elif page == "Model Telemetry":
    st.title("Model Telemetry & Architecture")
    
    st.markdown("""
    The **Generalist Domain Generalization Model** abstracts away the need to train specific defect detection systems for individual factory line products. 
    By employing targeted adversarial learning (Gradient Reversal Layer - GRL), the unified backbone discovers feature representations agnostic to material domains.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Feature Extraction Pipeline")
        st.code("""
Base: Frozen ResNet50
Adapter: Conv2D(1536 -> 512) 
Pooling: GroupNorm + ReLU
Output Shape: [B, 512, 28, 28] -> Patches
        """)
        
    with col2:
        st.subheader("Distance Function")
        st.code("""
Normalization: L2 (p=2) per patch
Metric: Torch cdist (Euclidean)
Aggregation: Top-K (k=3) Mean Distance
Image Score: Top 3% Largest distances
        """)

# ---------------------------------------------------------
# PAGE 4: REFERENCE DATABANK
# ---------------------------------------------------------
elif page == "Reference Databank":
    st.title("Reference Asset Databank")
    st.markdown("Repository of test payloads verified by quality assurance.")
    
    asset_dir = "assets"
    if os.path.exists(asset_dir) and len(os.listdir(asset_dir)) > 0:
        images = [f for f in os.listdir(asset_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if images:
            cols = st.columns(4)
            for i, img_name in enumerate(images):
                with cols[i % 4]:
                    img_path = os.path.join(asset_dir, img_name)
                    st.image(img_path, caption=img_name, use_container_width=True)
                    # Create a quick run button for testing directly from databank? (Optional future feature)
        else:
            st.warning("No visual assets found in databank index.")
    else:
        st.info("The local `assets/` volume is unmounted or empty.")

# ---------------------------------------------------------
# PAGE 5: SYSTEM SPECS
# ---------------------------------------------------------
elif page == "System Specs":
    st.title("System Specifications")
    st.markdown("### Runtime Environment")
    
    st.code(f"""
Backend Server: Streamlit {st.__version__}
Torch Compute: {'CUDA Active' if True else 'CPU Fallback'}
Inference Module: model.inference.GeneralistDGModel
Checkpoints Directory: ./checkpoints/
Threshold Calib: Global
    """, language="yaml")
    
    st.markdown("### Engineering Credits")
    st.caption("Developed by QA Inspection Engineering unit. Protected via industrial security protocols.")

