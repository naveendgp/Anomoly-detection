import streamlit as st
import os
from PIL import Image
import numpy as np
import time

# Local imports
from model.inference import run_inference
from utils.image_processing import draw_bounding_boxes, apply_heatmap_overlay

# Page Config
st.set_page_config(
    page_title="Surface Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional industrial look
st.markdown("""
<style>
    /* Global Styling */
    .stApp {
        background-color: #0e1117;
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Styling */
    .main-title {
        font-size: 2.8rem !important;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin-bottom: 0rem;
        padding-top: 1rem;
        letter-spacing: -1px;
    }
    .sub-title {
        font-size: 1.1rem !important;
        color: #8b949e;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    /* Cards & Containers */
    .st-emotion-cache-1y4p8pa {
        padding-top: 2rem;
    }
    div[data-testid="stVerticalBlock"] div[style*="flex-direction: column;"] > div[data-testid="stVerticalBlock"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    }
    
    /* Status indicators */
    .status-badge-ok {
        background: linear-gradient(135deg, #1f4227 0%, #0e291b 100%);
        border-left: 4px solid #3fb950;
        color: #3fb950;
        padding: 16px 20px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.1rem;
        display: flex;
        align-items: center;
        gap: 12px;
        box-shadow: 0 4px 12px rgba(63, 185, 80, 0.1);
    }
    .status-badge-error {
        background: linear-gradient(135deg, #4f1519 0%, #2f0b0f 100%);
        border-left: 4px solid #f85149;
        color: #f85149;
        padding: 16px 20px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1.1rem;
        display: flex;
        align-items: center;
        gap: 12px;
        box-shadow: 0 4px 12px rgba(248, 81, 73, 0.15);
    }
    
    /* Upload area styling */
    .stFileUploader > div > div {
        background-color: #0d1117;
        border: 2px dashed #30363d;
        border-radius: 12px;
    }
    .stFileUploader > div > div:hover {
        border-color: #58a6ff;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #238636;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background-color: #2ea043;
        box-shadow: 0 4px 12px rgba(46, 160, 67, 0.4);
    }
    
    /* Metrics override */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
    }
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


def render_run_detection():
    # Header Section
    st.markdown('<p class="main-title">Surface Quality AI Inspector</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">High-precision generalist anomaly detection for industrial manufacturing pipelines</p>', unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)

    # Wrap the main interface in a styled layout using columns for better spacing
    left_padding, main_content, right_padding = st.columns([1, 10, 1])
    
    with main_content:
        # File Upload Container
        with st.container():
            st.markdown("### 1. Acquire Image")
            uploaded_file = st.file_uploader("", type=['png', 'jpg', 'jpeg'], help="Drop a high-resolution surface scan here")
        
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except Exception as e:
                st.error(f"Error loading image: {e}")
                return
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Action Area
            col_preview, col_action = st.columns([3, 1], gap="large")
            
            with col_preview:
                st.markdown("#### Input Scan")
                # Add a subtle border to the image
                st.image(image, use_container_width=True, channels="RGB")
                
            with col_action:
                st.markdown("#### Processing")
                st.markdown("<div style='min-height: 10px;'></div>", unsafe_allow_html=True) # Spacer
                st.info("Resolution: {}x{}".format(*image.size))
                st.markdown("<div style='min-height: 20px;'></div>", unsafe_allow_html=True) # Spacer
                
                run_button = st.button("▶ Run Full Diagnostics", type="primary", use_container_width=True)
                
            if run_button:
                st.markdown("<hr style='border-color: #30363d; margin: 30px 0;'>", unsafe_allow_html=True)
                st.markdown("### 2. Analysis Results")
                
                # Progress indicator
                progress_bar = st.progress(0, text="Initializing tensor cores...")
                time.sleep(0.5)
                progress_bar.progress(30, text="Extracting multi-scale features...")
                time.sleep(0.5)
                progress_bar.progress(70, text="Comparing to normal manifold...")
                
                # Run Inference
                prediction, anomaly_score, output_heatmap, output_boxes = run_inference(image)
                
                progress_bar.progress(100, text="Analysis complete.")
                time.sleep(0.2)
                progress_bar.empty()
                
                # Results Dashboard
                res_col1, res_col2 = st.columns([1, 2], gap="large")
                
                with res_col1:
                    # Metric Area
                    st.markdown("#### Diagnostics Snapshot")
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    if prediction == "anomaly":
                        st.markdown(
                            '<div class="status-badge-error">'
                            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M12 22C17.5228 22 22 17.5228 22 12C22 6.47715 17.5228 2 12 2C6.47715 2 2 6.47715 2 12C2 17.5228 6.47715 22 12 22Z" stroke="#f85149" stroke-width="2"/><path d="M12 8V13" stroke="#f85149" stroke-width="2" stroke-linecap="round"/><path d="M12 16V16.5" stroke="#f85149" stroke-width="2" stroke-linecap="round"/></svg>'
                            'Critical Anomaly Detected'
                            '</div>', 
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="status-badge-ok">'
                            '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M22 11.08V12C21.9988 14.1564 21.3002 16.2547 20.0093 17.9818C18.7185 19.709 16.9033 20.9725 14.8354 21.5839C12.7674 22.1953 10.5573 22.1219 8.53447 21.3746C6.51168 20.6273 4.78465 19.2461 3.61096 17.437C2.43727 15.628 1.87979 13.4881 2.02168 11.3363C2.16356 9.18455 2.99721 7.13631 4.39828 5.49706C5.79935 3.85781 7.69279 2.71537 9.79619 2.24013C11.8996 1.7649 14.1003 1.98232 16.07 2.85999" stroke="#3fb950" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M22 4L12 14.01L9 11.01" stroke="#3fb950" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
                            'Surface Quality Acceptable'
                            '</div>', 
                            unsafe_allow_html=True
                        )
                        
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.metric(label="Anomaly Severity Score", value=f"{anomaly_score:.1%}")
                    
                    # Custom progress bar for score
                    bar_color = "#f85149" if prediction == "anomaly" else "#3fb950"
                    st.markdown(f"""
                        <div style="width: 100%; height: 8px; background-color: #30363d; border-radius: 4px; overflow: hidden; margin-top: -10px;">
                            <div style="width: {anomaly_score*100}%; height: 100%; background-color: {bar_color};"></div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("<div style='min-height: 40px;'></div>", unsafe_allow_html=True)
                    
                    st.markdown("#### Display Settings")
                    show_heatmap = st.toggle("Overlay Localization Heatmap", value=True)
                    show_bboxes = st.toggle("Draw Bounding Boxes", value=True)
                    
                
                with res_col2:
                    st.markdown("#### High-Resolution Anomaly Map")
                    
                    vis_image = np.array(image.copy())
                    
                    if show_heatmap and prediction == "anomaly":
                        vis_image = apply_heatmap_overlay(vis_image, output_heatmap, alpha=0.6)
                        
                    if show_bboxes and prediction == "anomaly" and output_boxes:
                        vis_image = draw_bounding_boxes(vis_image, output_boxes, color=(248, 81, 73), thickness=4)
                        
                    # Display the final composed image
                    st.image(vis_image, use_container_width=True)
                    
                    # Download mechanism
                    result_pil = Image.fromarray(vis_image)
                    import io
                    buf = io.BytesIO()
                    result_pil.save(buf, format="JPEG", quality=95)
                    byte_im = buf.getvalue()
                    
                    col_dl1, col_dl2 = st.columns([1, 1])
                    with col_dl2:
                        st.download_button(
                            label="⬇ Export Report Image",
                            data=byte_im,
                            file_name="anomaly_report.jpg",
                            mime="image/jpeg",
                            use_container_width=True
                        )

# Main Application
def main():
    render_run_detection()

if __name__ == '__main__':
    main()
