import streamlit as st
import os
from search import KeyframeSearch 
from ocr_search import OCRSearch
from transcript_search import TranscriptSearch

@st.cache_resource
def load_search_engine():
    print("Initializing search system, please wait...")
    FAISS_INDEX_FILE = 'faiss_index.bin'
    MAPPING_FILE = 'mapping.json'

    if not os.path.exists(FAISS_INDEX_FILE) or not os.path.exists(MAPPING_FILE):
        st.error("Error: 'faiss_index.bin' or 'mapping.json' not found. Please run 'mapping.py' and 'build_index.py' first.")
        st.stop()
    
    engine = KeyframeSearch(FAISS_INDEX_FILE, MAPPING_FILE)
    print("System is ready!")
    return engine

@st.cache_resource
def load_ocr_search_engine():
    print("Initializing OCR search system, please wait...")
    MAPPING_FILE = 'mapping.json'

    if not os.path.exists(MAPPING_FILE):
        st.error("Error: 'mapping.json' not found. Please run 'mapping.py' first.")
        st.stop()
    
    ocr_engine = OCRSearch(MAPPING_FILE)
    print("OCR System is ready!")
    return ocr_engine

@st.cache_resource
def load_transcript_search_engine():
    print("Initializing transcript search system, please wait...")
    MAPPING_FILE = 'mapping.json'

    if not os.path.exists(MAPPING_FILE):
        st.error("Error: 'mapping.json' not found. Please run 'mapping.py' first.")
        st.stop()
    
    transcript_engine = TranscriptSearch(MAPPING_FILE)
    print("Transcript System is ready!")
    return transcript_engine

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
    # with col4:
    #     export_button = st.button("Export Selected Keyframes") # will need this feature in the future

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

    # Display results if they exist
    if st.session_state["search_results"]:
        results = st.session_state["search_results"]
        
        cols = st.columns(4)
        for i, res in enumerate(results):
            col = cols[i % 4]
            with col:
                # Get info from the result
                img_path = res['image_path']
                video_id = res['video_id']
                timestamp = res['timestamp']
                frame_index = res['frame_index']
                score = res['final_score']
                keyframe_id = res['keyframe_id']
                
                # Display image and score
                if os.path.exists(img_path):
                    st.image(img_path, caption=f"Score: {score:.4f}", width=350)
                else:
                    st.error(f"Image not found: {img_path}")

                # Display OCR text
                if res.get('ocr_text'):
                    st.text_area("OCR Text", 
                                 value=res['ocr_text'], 
                                 height=100,
                                 key=f"ocr_text_{keyframe_id}"
                    )

                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button(f"View", key=f"view_{keyframe_id}"):
                        play_dialog(video_id, timestamp)
                with btn_col2:
                    if st.button(f"Zoom", key=f"zoom_{keyframe_id}"):
                        zoom_image_dialog(img_path, f"Video: {video_id}, Timestamp: {timestamp:.2f}s, Frame Index: {frame_index}, Score: {score:.4f}")

    # if export_button:
        # Implement export in future