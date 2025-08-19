import numpy as np
import faiss
import os
from natsort import natsorted

def building_faiss_index(features_dir, output_index_path):

    print(f"Starting to scan for feature files in '{features_dir}'...")
    
    try:
        npy_files = natsorted([f for f in os.listdir(features_dir) if f.endswith('.npy')])
        if not npy_files:
            print(f"Error: No .npy files found in the directory '{features_dir}'.")
            return
    except FileNotFoundError:
        print(f"Error: Features directory not found at '{features_dir}'.")
        return

    print(f"Found {len(npy_files)} feature files. Loading and concatenating...")

    all_features_list = []
    for npy_file in npy_files:
        file_path = os.path.join(features_dir, npy_file)
        features = np.load(file_path)
        all_features_list.append(features)
    
    keyframe_features = np.vstack(all_features_list).astype('float32')
    
    num_vectors, dim = keyframe_features.shape
    print(f"Successfully loaded and concatenated. Total vectors: {num_vectors}, dimension: {dim}.")

    # L2 normalize the vectors
    faiss.normalize_L2(keyframe_features)

    # Initialize and build the FAISS index
    index = faiss.IndexFlatIP(dim)
    index.add(keyframe_features)
    print(f"Index built successfully with {index.ntotal} vectors.")

    # Save the index to a file
    print(f"Saving index to file '{output_index_path}'...")
    faiss.write_index(index, output_index_path)

if __name__ == '__main__':
    
    FEATURES_DIR = 'clip-features-32'
    OUTPUT_INDEX_FILE = 'faiss_index.bin'
    
    building_faiss_index(FEATURES_DIR, OUTPUT_INDEX_FILE)