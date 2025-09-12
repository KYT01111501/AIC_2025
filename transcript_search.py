import os
import json
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class TranscriptSearch:
    def __init__(self, mapping_path,
                 faiss_index_file="transcript_faiss.index",
                 seg_cache_file="transcript_segments.json"):
        print("Initializing Hybrid Transcript Search system...")

        # Load mapping.json data
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.mapping_data = json.load(f)

        self.video_to_keyframes = self._map_videos_to_keyframes()

        # Load FAISS index & segment metadata (fast transcript search)
        if not os.path.exists(faiss_index_file) or not os.path.exists(seg_cache_file):
            raise FileNotFoundError(
                f"Missing {faiss_index_file} or {seg_cache_file}. "
                f"Please run build_transcript_index.py first."
            )

        self.index = faiss.read_index(faiss_index_file)
        with open(seg_cache_file, "r", encoding="utf-8") as f:
            self.segment_list = json.load(f)

        # Load embedding model (semantic transcript search)
        self.model = SentenceTransformer("keepitreal/vietnamese-sbert")

        print("Transcript Search system is ready!")

    def _map_videos_to_keyframes(self):
        video_map = {}
        for kf in self.mapping_data:
            video_map.setdefault(kf["video_id"], []).append(kf)
        for vid in video_map:
            video_map[vid] = sorted(video_map[vid], key=lambda x: x["timestamp"])
        return video_map

    def _get_best_keyframe(self, vid, seg_start):
        """Tìm keyframe ngay trước hoặc bằng thời điểm segment."""
        kfs = self.video_to_keyframes[vid]
        before_kfs = [kf for kf in kfs if kf["timestamp"] <= seg_start]
        return before_kfs[-1] if before_kfs else kfs[0]

    def _highlight(self, text, query):
        """Highlight từ khóa tìm thấy trong transcript bằng HTML <mark>"""
        q = query.lower()
        t = text.lower()
        idx = t.find(q)
        if idx >= 0:
            return (
                text[:idx] + 
                f"<mark>{text[idx:idx+len(q)]}</mark>" + 
                text[idx+len(q):]
            )
        return text

    def search(self, text_query, top_k=50, fuzzy_threshold=80):
        text_query = text_query.lower()
        results = []

        # Fuzzy Search 
        for seg_meta in self.segment_list:
            score = fuzz.partial_ratio(text_query, seg_meta["text"])
            if score >= fuzzy_threshold:
                vid = seg_meta["video_id"]
                seg_start = seg_meta["start"]
                best_kf = self._get_best_keyframe(vid, seg_start)

                results.append({
                    "keyframe_id": best_kf["keyframe_id"],
                    "final_score": score / 100.0,
                    "video_id": vid,
                    "timestamp": max(0, seg_start - 2),
                    "frame_index": best_kf["frame_index"],
                    "image_path": best_kf["img_path"],
                    "method": "fuzzy",
                    "text": self._highlight(seg_meta["text"], text_query)
                })

        # Semantic Search (FAISS)
        query_emb = self.model.encode([text_query], convert_to_numpy=True)
        faiss.normalize_L2(query_emb)  # normalize để cosine similarity
        scores, idxs = self.index.search(query_emb, top_k)

        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            seg_meta = self.segment_list[idx]
            vid = seg_meta["video_id"]
            seg_start = seg_meta["start"]
            best_kf = self._get_best_keyframe(vid, seg_start)

            results.append({
                "keyframe_id": best_kf["keyframe_id"],
                "final_score": float(score),
                "video_id": vid,
                "timestamp": max(0, seg_start - 2),
                "frame_index": best_kf["frame_index"],
                "image_path": best_kf["img_path"],
                "method": "semantic",
                "text": self._highlight(seg_meta["text"], text_query)
            })

        # Merge and sort results by final_score
        results = sorted(results, key=lambda x: x["final_score"], reverse=True)
        return results[:top_k]
