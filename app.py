import streamlit as st
import os
from search import KeyframeSearch 
from ocr_search import OCRSearch
from transcript_search import TranscriptSearch

@st.cache_resource
def load_search_engine():
    FAISS_INDEX_FILE = 'faiss_index.bin'
    MAPPING_FILE = 'mapping.json'

    if not os.path.exists(FAISS_INDEX_FILE) or not os.path.exists(MAPPING_FILE):
        st.error("Error: 'faiss_index.bin' or 'mapping.json' not found. Run 'mapping.py' and 'build_index.py' first.")
        st.stop()
    
    return KeyframeSearch(FAISS_INDEX_FILE, MAPPING_FILE)

@st.cache_resource
def load_ocr_search_engine():
    MAPPING_FILE = 'mapping.json'
    if not os.path.exists(MAPPING_FILE):
        st.error("Error: 'mapping.json' not found. Run 'mapping.py' first.")
        st.stop()
    
    return OCRSearch(MAPPING_FILE)

@st.cache_resource
def load_transcript_search_engine():
    MAPPING_FILE = 'mapping.json'
    if not os.path.exists(MAPPING_FILE):
        st.error("Error: 'mapping.json' not found. Run 'mapping.py' first.")
        st.stop()
    
    return TranscriptSearch(MAPPING_FILE)

search_engine = load_search_engine()
ocr_search_engine = load_ocr_search_engine()
transcript_search_engine = load_transcript_search_engine()

if "search_results" not in st.session_state:
    st.session_state["search_results"] = []

@st.dialog("Play Source Video")
def play_dialog(video_id, timestamp):
    video_path = os.path.join('source', 'video', f"{video_id}.mp4")
    if os.path.exists(video_path):
        st.write(f"Playing video: {video_id}.mp4")
        st.video(video_path, start_time=int(timestamp))
    else:
        st.error(f"Video file not found at: {video_path}")

@st.dialog("Zoom Keyframe")
def zoom_image_dialog(image_path, caption):
    st.image(image_path, caption=caption, use_container_width=True)

if __name__ == "__main__":
    st.set_page_config(layout="wide")
    
    st.markdown("""
        <style>
        button[title="View fullscreen"]{ visibility: hidden; }
        mark { background-color: yellow; color: black; }
        </style>
    """, unsafe_allow_html=True)

    st.header("Haibara AI Video Search System")

    search_term = st.text_area("Enter your query here:", height=100)
    query_id = st.text_input("Query ID (for export):", value="query-01")

    col1, col2, col3, col4 = st.columns([2, 2, 2, 6])
    with col1:
        search_button = st.button("Keyframe Search", type="primary")
    with col2:
        ocr_search_button = st.button("OCR Search")
    with col3:
        transcript_search_button = st.button("Transcript Search")

    if search_button:
        if search_term:
            with st.spinner("Performing keyframe search..."):
                st.session_state["search_results"] = search_engine.search(
                    text_query=search_term,
                    top_k=100, 
                    rerank_k=50,
                    image_weight=0.6,
                    object_weight=0.4
                )
        else:
            st.warning("Please enter a query.")

    if ocr_search_button:
        if search_term:
            with st.spinner("Performing OCR search..."):
                st.session_state["search_results"] = ocr_search_engine.search(
                    text_query=search_term,
                    top_k=500
                )
        else:
            st.warning("Please enter a query.")

    if transcript_search_button:
        if search_term:
            with st.spinner("Performing transcript search..."):
                st.session_state["search_results"] = transcript_search_engine.search(
                    text_query=search_term,
                    top_k=500
                )
        else:
            st.warning("Please enter a query.")

    # Display results
    if st.session_state["search_results"]:
        results = st.session_state["search_results"]
        
        cols = st.columns(4)
        for i, res in enumerate(results):
            col = cols[i % 4]
            with col:
                img_path = res['image_path']
                video_id = res['video_id']
                timestamp = res['timestamp']
                frame_index = res['frame_index']
                score = res['final_score']
                keyframe_id = res['keyframe_id']
                method = res.get("method", "N/A")
                transcript_text = res.get("text", "")

                # Show image + method
                if os.path.exists(img_path):
                    st.image(img_path, caption=f"[{method}] Score: {score:.4f}", width=350)
                else:
                    st.error(f"Image not found: {img_path}")

                # Show transcript with highlight
                if transcript_text:
                    st.markdown(
                        f"<div style='background:#262730;color:white;padding:10px;border-radius:5px;margin-bottom:10px;'>{transcript_text}</div>",
                        unsafe_allow_html=True
                    )

                # Buttons
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button(f"View", key=f"view_{keyframe_id}"):
                        play_dialog(video_id, timestamp)
                with btn_col2:
                    if st.button(f"Zoom", key=f"zoom_{keyframe_id}"):
                        zoom_image_dialog(img_path, f"Video: {video_id}, Timestamp: {timestamp:.2f}s, Frame Index: {frame_index}, Score: {score:.4f}")
