import os, json
from natsort import natsorted
import easyocr
import cv2

def preprocess_image(img_path, metadata_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"cannot read: {img_path}")

    crop_bottom = False
    if metadata_path and os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            author = metadata.get("author", "").lower()
            if "60 giây" in author:
                crop_bottom = True
        except Exception as e:
            print(f"cannot read metadata {metadata_path}: {e}")

    if crop_bottom:
        h, w = img.shape[:2]
        img = img[: int(h * 0.9), :] #cut 10% of the bottom of image (ted ticker)

    return img

def extract_ocr(input_dir, output_dir):
    # Initialize OCR reader
    reader = easyocr.Reader(['en', 'vi'], gpu=False)  # Set gpu=True if you have CUDA
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"input: {input_dir}")
    print(f"output: {output_dir}")
    
    # Process each video folder
    for video_folder in natsorted(os.listdir(input_dir)):
        video_path = os.path.join(input_dir, video_folder)
        
        if not os.path.isdir(video_path):
            continue
        
        output_video_dir = os.path.join(output_dir, video_folder)
        os.makedirs(output_video_dir, exist_ok=True)
        
        # Get images
        images = natsorted([
            f for f in os.listdir(video_path) 
            if f.lower().endswith(('.jpg', '.png', '.jpeg'))
        ])
        
        print(f"\n{video_path}: {len(images)} images")
        
        for img_file in images:
            img_path = os.path.join(video_path, img_file)
            json_file = os.path.splitext(img_file)[0] + '.json'
            json_path = os.path.join(output_video_dir, json_file)
            metadata_path = os.path.join('media-info', f"{video_folder}.json")
            
            # Skip if exists
            if os.path.exists(json_path):
                print(f"SKIP - {video_path}\\{img_file} already exists.")
                continue
            # Preprocess image
            img = preprocess_image(img_path, metadata_path)
            
            try:
                # OCR extraction
                results = reader.readtext(img, detail=0, paragraph=True)
                text = ' '.join(results) if results else ""
                
                # Save
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump({'ocr_text': text}, f, ensure_ascii=False, indent=2)
                    
                print(f"{video_path}\\{img_file} done!")
                
            except Exception as e:
                # Save error
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump({'ocr_text': '', 'error': str(e)}, f)
                print(f"FAIL - {img_file}: {e}")
        print(f"{video_path} done! OCR completed!")
# Usage
if __name__ == "__main__":
    #KEYFRAMES_DIR = 'source/keyframes'
    KEYFRAMES_DIR = 'source/test_ocr'
    OUTPUT_DIR = 'source/ocr'
    extract_ocr(KEYFRAMES_DIR, OUTPUT_DIR)
