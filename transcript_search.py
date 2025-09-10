import json
import os
import csv

class TranscriptSearch:
    def __init__(self, mapping_path, transcript_dir='data-staging/transcripts',
                 ts_dir='data-staging/audio-chunk-timestamps'):
        self.transcript_dir = transcript_dir
        self.ts_dir = ts_dir
        with open(mapping_path, 'r', encoding='utf-8') as f:
            self.mapping_data = json.load(f)

        self.video_to_keyframes = self._map_videos_to_keyframes()
        self.segment_data = self._load_segment_data()  # load transcript + timestamps

    def _map_videos_to_keyframes(self):
        video_map = {}
        for kf in self.mapping_data:
            video_map.setdefault(kf["video_id"], []).append(kf)
        # sort keyframes by timestamp
        for vid in video_map:
            video_map[vid] = sorted(video_map[vid], key=lambda x: x["timestamp"])
        return video_map

    def _load_segment_data(self):
        segs = {}
        for vid in self.video_to_keyframes:
            ts_path = os.path.join(self.ts_dir, f"{vid}.csv")
            tr_path = os.path.join(self.transcript_dir, f"{vid}.txt")
            if os.path.exists(ts_path) and os.path.exists(tr_path):
                # read transcript and timestamps line by line
                with open(tr_path, 'r', encoding='utf-8') as ftxt, \
                     open(ts_path, 'r', encoding='utf-8') as fts:
                    lines = [l.strip().lower() for l in ftxt if l.strip()]
                    reader = csv.DictReader(fts)
                    segments = []
                    for row, txt in zip(reader, lines):
                        segments.append({
                            "start": float(row["start_time"]),
                            "end": float(row["end_time"]),
                            "text": txt
                        })
                    segs[vid] = segments
        return segs

    def search(self, text_query, top_k=50):
        text_query = text_query.lower()
        results = []

        for vid, segs in self.segment_data.items():
            for seg in segs:
                if text_query in seg["text"]:
                    # find keyframe before or at seg["start"]
                    kfs = self.video_to_keyframes[vid]
                    best_kf = min(
                        kfs, key=lambda kf: abs(kf["timestamp"] - seg["start"])
                    )
                    # or take the nearest keyframe <= start
                    before_kfs = [kf for kf in kfs if kf["timestamp"] <= seg["start"]]
                    if before_kfs:
                        best_kf = before_kfs[-1]

                    results.append({
                        "keyframe_id": best_kf["keyframe_id"],
                        "final_score": 1.0,
                        "video_id": vid,
                        "timestamp": max(0, seg["start"] - 2),  # 2 sec before
                        "frame_index": best_kf["frame_index"],
                        "image_path": best_kf["img_path"],
                    })
                    break  # only take the first match for each video

        return results[:top_k]