import json
import os
import re

class OCRSearch:
    def __init__(self, mapping_path):
        print("Initializing OCR Search system...")
        try:
            with open(mapping_path, 'r', encoding='utf-8') as f:
                self.mapping_data = json.load(f)
        except FileNotFoundError:
            print(f"Error: Mapping file not found at '{mapping_path}'")
            self.mapping_data = []
        
        self.preprocessed_ocr = self._preprocess_ocr_data()
        print("OCR Search system is ready.")

    def _get_ocr_text_from_path(self, ocr_path):
        if not ocr_path or not os.path.exists(ocr_path):
            return ""
        try:
            with open(ocr_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("ocr_text", "")
        except (json.JSONDecodeError, KeyError):
            return ""

    def _preprocess_ocr_data(self):
        processed_data = []
        for keyframe_info in self.mapping_data:
            ocr_text = self._get_ocr_text_from_path(keyframe_info.get("ocr_json_path"))
            if ocr_text:
                processed_data.append({
                    "info": keyframe_info,
                    "ocr_text_lower": ocr_text.lower()
                })
        return processed_data

    def search(self, text_query, top_k=100):
        if not text_query:
            return []

        print(f"\nPerforming exact OCR search for query: '{text_query}'...")
        lower_text_query = text_query.lower()

        matched_items = [
            item for item in self.preprocessed_ocr 
            if lower_text_query in item["ocr_text_lower"]
        ]

        ocr_results = []
        for item in matched_items:
            keyframe_info = item["info"]
            ocr_results.append({
                "keyframe_id": keyframe_info["keyframe_id"],
                "final_score": 1.0,  # Placeholder score for UI compatibility
                "video_id": keyframe_info["video_id"],
                "timestamp": keyframe_info["timestamp"],
                "frame_index": keyframe_info["frame_index"],
                "image_path": keyframe_info["img_path"],
                "ocr_text": self._get_ocr_text_from_path(keyframe_info.get("ocr_json_path"))
            })
        if len(ocr_results) == 0:
            print("No matches found.")
        return ocr_results[:top_k]