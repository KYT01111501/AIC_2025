import torch
import clip
import faiss
import json
import numpy as np
from PIL import Image
import os

class KeyframeSearch:
    def __init__(self, index_path, mapping_path, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        print(f"Using device: {self.device}")

        print("Loading CLIP model (ViT-B/32)...")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

        print(f"Loading FAISS index from '{index_path}'...")
        self.index = faiss.read_index(index_path) #get FAISS index from file faiss_index.bin

        print(f"Loading mapping file from '{mapping_path}'...")
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.mapping_data = json.load(f)
        
        print("Search system is ready.")

    def _get_objects_from_path(self, object_path, confidence_threshold=0.4):

        if not object_path or not os.path.exists(object_path):
            return []
        try:
            with open(object_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            entities = data.get("detection_class_entities", [])
            scores = data.get("detection_scores", [])
            
            filtered_objects = []
            for i in range(len(entities)):
                # Check if the score exists and is above the threshold
                if i < len(scores) and float(scores[i]) >= confidence_threshold:
                    filtered_objects.append(entities[i].lower())
            
            return list(set(filtered_objects))
        except (json.JSONDecodeError, KeyError, ValueError):
            return []

    #OCR text
    def _get_ocr_text_from_path(self, ocr_path):
        """Extract OCR text from JSON file"""
        if not ocr_path or not os.path.exists(ocr_path):
            return ""
        
        try:
            with open(ocr_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Get OCR text from JSON format
            ocr_text = data.get("ocr_text", "")
            
            # Clean and validate text
            if ocr_text and len(ocr_text.strip()) > 2:
                return ocr_text.strip()
            
            return ""
        
        except (json.JSONDecodeError, KeyError, ValueError):
            return ""
        
    def search(self, text_query, top_k=5, rerank_k=50, image_weight=0.55, object_weight=0.35, ocr_weight=0.1):

        if not text_query:
            return []

        print(f"\nSearching for query: '{text_query}'...")

        with torch.no_grad(): # Disable gradient calculation - we don't need to compute gradients for the search
            text_inputs = clip.tokenize([text_query]).to(self.device) # Tokenize and move to device
            text_features = self.model.encode_text(text_inputs) # Encode text features
            text_features_np = text_features.cpu().numpy().astype('float32') # Convert to NumPy array
            faiss.normalize_L2(text_features_np) # Normalize text input features -> vector [1, 512]

            #distances: [1, rerank_k] -> similarity scores
            #indices: [1, rerank_k] -> keyframe IDs
            distances, indices = self.index.search(text_features_np, rerank_k) # Search in FAISS index with 'rerank_k' results

            ranked_results = [] #ranked result list
            for i in range(len(indices[0])):
                keyframe_id = indices[0][i]
                score_image = distances[0][i]
                
                # #check index
                # print("type(mapping_data) =", type(self.mapping_data))
                # try:
                #     print("len(mapping_data) =", len(self.mapping_data))
                # except Exception:
                #     pass
                # print("keyframe_id from FAISS =", keyframe_id)
                # #check index end

                keyframe_info = self.mapping_data[keyframe_id] #get keyframe data from mapping.json
                
                # Get the list of objects filtered by confidence
                detected_objects = self._get_objects_from_path(keyframe_info.get("objects_json_path"))

                # Compute object similarity score
                score_object = 0.0
                if detected_objects:
                    object_sentence = f"a photo of {', '.join(detected_objects)}"
                    obj_text_inputs = clip.tokenize([object_sentence], truncate=True).to(self.device)
                    obj_text_features = self.model.encode_text(obj_text_inputs)
                    
                    obj_text_features_np = obj_text_features.cpu().numpy().astype('float32')
                    faiss.normalize_L2(obj_text_features_np)
                    score_object = (text_features_np @ obj_text_features_np.T).item()

                #OCR score
                ocr_text = self._get_ocr_text_from_path(keyframe_info.get("ocr_json_path"))
                score_ocr = 0.0
                if ocr_text:
                    ocr_text_inputs = clip.tokenize([ocr_text], truncate=True).to(self.device)
                    ocr_text_features = self.model.encode_text(ocr_text_inputs)
                    ocr_text_features_np = ocr_text_features.cpu().numpy().astype('float32')
                    faiss.normalize_L2(ocr_text_features_np)
                    score_ocr = (text_features_np @ ocr_text_features_np.T).item()

                final_score = (image_weight * score_image) + (object_weight * score_object) + (ocr_weight * score_ocr)

                ranked_results.append({
                    "keyframe_id": keyframe_id,
                    "final_score": float(final_score),
                    "score_image": float(score_image),
                    "score_object": float(score_object),
                    "score_ocr": float(score_ocr),
                    "video_id": keyframe_info["video_id"],
                    "timestamp": keyframe_info["timestamp"],
                    "frame_index": keyframe_info["frame_index"],
                    "image_path": keyframe_info["img_path"],
                    "detected_objects": detected_objects,
                    "ocr_text": ocr_text
                })
            
            ranked_results.sort(key=lambda x: x['final_score'], reverse=True)

        return ranked_results[:top_k]

if __name__ == '__main__':
    FAISS_INDEX_FILE = 'faiss_index.bin'
    MAPPING_FILE = 'mapping.json'
    
    search_engine = KeyframeSearch(FAISS_INDEX_FILE, MAPPING_FILE)

    query = "a person giving a presentation on a stage" # Example query
    
    top_results = search_engine.search(query, top_k=5, rerank_k=50, image_weight=0.6, object_weight=0.4)

    if not top_results:
        print("No results found.")
    else:
        for res in top_results:
            timestamp_str = f"{res['timestamp']:.2f}s" if res['timestamp'] is not None else "N/A"
            print(f"  - ID: {res['keyframe_id']}, Video: {res['video_id']}, Timestamp: {timestamp_str}, Frame Index: {res['frame_index']}, Final Score: {res['final_score']:.4f}")
            print(f"    (Image Score: {res['score_image']:.4f}, Object Score: {res['score_object']:.4f})")
            print(f"    Path: {res['image_path']}")
            print(f"    Detected Objects (confidence > 0.4): {res['detected_objects']}")
            # try:
            #     img = Image.open(res['image_path'])
            #     img.show()
            # except FileNotFoundError:
            #     print(f"    Error: Image file not found at '{res['image_path']}'")
