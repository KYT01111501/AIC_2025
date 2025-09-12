import os
import json
import csv
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MAPPING_FILE = "mapping.json"
TRANSCRIPT_DIR = "data-staging/transcripts"
TS_DIR = "data-staging/audio-chunk-timestamps"

FAISS_INDEX_FILE = "transcript_faiss.index"
SEG_CACHE_FILE = "transcript_segments.json"

def load_mapping(mapping_path):
    with open(mapping_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_segments(mapping_data):
    video_map = {}
    for kf in mapping_data:
        video_map.setdefault(kf["video_id"], []).append(kf)

    segs = []
    for vid in video_map:
        ts_path = os.path.join(TS_DIR, f"{vid}.csv")
        tr_path = os.path.join(TRANSCRIPT_DIR, f"{vid}.txt")
        if os.path.exists(ts_path) and os.path.exists(tr_path):
            with open(tr_path, 'r', encoding='utf-8') as ftxt, \
                 open(ts_path, 'r', encoding='utf-8') as fts:
                lines = [l.strip().lower() for l in ftxt if l.strip()]
                reader = csv.DictReader(fts)
                for row, txt in zip(reader, lines):
                    segs.append({
                        "video_id": vid,
                        "start": float(row["start_time"]),
                        "end": float(row["end_time"]),
                        "text": txt
                    })
    return segs

def build_index(segments, model_name="keepitreal/vietnamese-sbert", batch_size=64):
    print(f"Loading model {model_name} ...")
    model = SentenceTransformer(model_name)

    texts = [seg["text"] for seg in segments]
    print(f"Encoding {len(texts)} transcript segments ...")
    embeddings = model.encode(
        texts, 
        batch_size=batch_size, 
        show_progress_bar=True, 
        convert_to_numpy=True
    )

    print("Normalizing embeddings ...")
    faiss.normalize_L2(embeddings)

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    print(f"Saving FAISS index to {FAISS_INDEX_FILE}")
    faiss.write_index(index, FAISS_INDEX_FILE)

    print(f"Saving metadata to {SEG_CACHE_FILE}")
    with open(SEG_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False)

    print("✅ Build transcript FAISS index DONE!")

if __name__ == "__main__":
    if not os.path.exists(MAPPING_FILE):
        print(f"Error: {MAPPING_FILE} not found. Run mapping.py first.")
        exit(1)

    mapping_data = load_mapping(MAPPING_FILE)
    segments = load_segments(mapping_data)

    if not segments:
        print("Error: No transcript segments found. Run transcript extraction first.")
        exit(1)

    build_index(segments)
