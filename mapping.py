import os
import json
import csv
from natsort import natsorted

def create_mapping(base_dir, output_file):

    keyframes_dir = os.path.join(base_dir, 'source', 'keyframes')
    timestamps_dir = os.path.join(base_dir, 'map-keyframes')

    if not os.path.isdir(keyframes_dir):
        print(f"Error: Directory '{keyframes_dir}' not found. Please check the path.")
        return

    mapping_data = []
    keyframe_id_counter = 0

    video_folders = natsorted([d for d in os.listdir(keyframes_dir) if os.path.isdir(os.path.join(keyframes_dir, d))])
    print(f"Starting to scan {len(video_folders)} video folders...")

    for video_id in video_folders:
        keyframe_details_list = []
        timestamp_csv_path = os.path.join(timestamps_dir, f"{video_id}.csv")
        if os.path.exists(timestamp_csv_path):
            try:
                with open(timestamp_csv_path, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader)  # Skip the header row
                    for row in reader:
                        details = {
                            'timestamp': float(row[1]), # 'pts_time' column
                            'frame_index': int(row[3])  # 'frame_index' column
                        }
                        keyframe_details_list.append(details)
            except Exception as e:
                print(f"Warning: Could not read timestamp file '{timestamp_csv_path}'. Error: {e}")
        
        metadata_json_path_str = os.path.join('media-info', f"{video_id}.json").replace('\\', '/')
        if not os.path.exists(os.path.join(base_dir, metadata_json_path_str)):
            metadata_json_path_str = None

        video_keyframes_path = os.path.join(keyframes_dir, video_id)
        frame_files = natsorted([f for f in os.listdir(video_keyframes_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

        for frame_index, frame_file in enumerate(frame_files):
            frame_name_without_ext = os.path.splitext(frame_file)[0]
            
            timestamp = None
            frame_idx = None

            if frame_index < len(keyframe_details_list):
                details = keyframe_details_list[frame_index]
                timestamp = details['timestamp']
                frame_idx = details['frame_index']

            img_path = os.path.join('source', 'keyframes', video_id, frame_file).replace('\\', '/')
            objects_json_path = os.path.join('source', 'objects', video_id, f"{frame_name_without_ext}.json").replace('\\', '/')
            
            if not os.path.exists(os.path.join(base_dir, objects_json_path)):
                objects_json_path = None
            
            transcript_candidate = os.path.join(base_dir, 'data-staging', 'transcripts', f'{video_id}.txt')
            if os.path.exists(transcript_candidate):
                transcript_path_str = transcript_candidate.replace('\\', '/')
            else:
                transcript_path_str = None    
            keyframe_entry = {
                "keyframe_id": keyframe_id_counter,
                "video_id": video_id,
                "timestamp": timestamp,
                "frame_index": frame_idx,
                "img_path": img_path,
                "objects_json_path": objects_json_path,
                "metadata_json_path": metadata_json_path_str,
                "transcript_path": transcript_path_str
            }
            
            mapping_data.append(keyframe_entry)
            keyframe_id_counter += 1

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(mapping_data, f, indent=4)
        
    print(f"Successfully created mapping file at '{output_file}' with {len(mapping_data)} keyframes.")

if __name__ == '__main__':
    
    BASE_DATA_DIR = '.' 
    OUTPUT_JSON_FILE = 'mapping.json'
    
    create_mapping(BASE_DATA_DIR, OUTPUT_JSON_FILE)