import os
import json
import csv
from natsort import natsorted

def create_mapping(base_dir, output_file):

    keyframes_dir = os.path.join(base_dir, 'source', 'keyframes') #keyframes directory
    timestamps_dir = os.path.join(base_dir, 'map-keyframes') #directory with timestamp CSV files
    #timestamps used for mapping keyframes to their corresponding timestamps
    # Why do we need to map keyframes to timestamps? 
    # To synchronize visual content with audio or other time-based data.
    # This mapping allows for precise alignment of keyframes with their corresponding timestamps.

    #check keyframes directory
    if not os.path.isdir(keyframes_dir):
        print(f"Error: Directory '{keyframes_dir}' not found. Please check the path.")
        return

    # MAPPING DATA FROM SEPARATE DIRECTORIES
    mapping_data = []
    keyframe_id_counter = 0

    video_folders = natsorted([d for d in os.listdir(keyframes_dir) if os.path.isdir(os.path.join(keyframes_dir, d))])
    print(f"Starting to scan {len(video_folders)} video folders...")

    for video_id in video_folders:
        #LIST OF KEYFRAMES DETAILS
        keyframe_details_list = []
        timestamp_csv_path = os.path.join(timestamps_dir, f"{video_id}.csv") #link correct video folder to timestamp CSV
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
                        keyframe_details_list.append(details) #list [ set {keyframe details} ]
            except Exception as e:
                print(f"Warning: Could not read timestamp file '{timestamp_csv_path}'. Error: {e}")
        
        # Prepare metadata JSON path
        metadata_json_path_str = os.path.join('media-info', f"{video_id}.json").replace('\\', '/')
        if not os.path.exists(os.path.join(base_dir, metadata_json_path_str)):
            metadata_json_path_str = None

        # video keyframes path
        video_keyframes_path = os.path.join(keyframes_dir, video_id)
        # list all keyframe image files - natsorted is used for natural sorting with method
        frame_files = natsorted([f for f in os.listdir(video_keyframes_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        # example: frame_files = ['frame_0001.jpg', 'frame_0002.jpg', 'frame_010.jpg', ...]
        
        # -> enumerate: [(0, 'frame_0001.jpg'), (1, 'frame_0002.jpg'), (2, 'frame_010.jpg'), ...]
        # -> add frame_index to frame_files
        for frame_index, frame_file in enumerate(frame_files):
            frame_name_without_ext = os.path.splitext(frame_file)[0] #remove file extension, ex: frame_0001

            # Initialize timestamp and frame index
            timestamp = None
            frame_idx = None

            if frame_index < len(keyframe_details_list):
                details = keyframe_details_list[frame_index]
                timestamp = details['timestamp']
                frame_idx = details['frame_index']

            img_path = os.path.join('source', 'keyframes', video_id, frame_file).replace('\\', '/')
            objects_json_path = os.path.join('source', 'objects', video_id, f"{frame_name_without_ext}.json").replace('\\', '/')
            #update OCR path
            ocr_json_path = os.path.join('source', 'ocr', video_id, f"{frame_name_without_ext}.json").replace('\\', '/')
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
                "ocr_json_path": ocr_json_path, #update OCR path
                "transcript_path": transcript_path_str, #transcript path
                "metadata_json_path": metadata_json_path_str
            }
            
            mapping_data.append(keyframe_entry)
            keyframe_id_counter += 1

    #create a json file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(mapping_data, f, indent=4)
        
    print(f"Successfully created mapping file at '{output_file}' with {len(mapping_data)} keyframes.")

if __name__ == '__main__':
    
    BASE_DATA_DIR = '.' 
    OUTPUT_JSON_FILE = 'mapping.json'
    
    create_mapping(BASE_DATA_DIR, OUTPUT_JSON_FILE)