import pytesseract
import json
import os
import re
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def check_vietnamese_support():
    try:
        languages = pytesseract.get_languages()
        if 'vie' in languages:
            print("Vietnamese language support is available.")
            return True
        else:
            print("Vietnamese language support is NOT available.")
            return False
    except Exception as e:
        print(f"Error checking Vietnamese support: {e}")
        return False

def simple_clean_text(text):
    """Simple text cleaning - remove unreasonable characters"""
    if not text or len(text.strip()) < 2:
        return ""
    
    #remove spaces
    text = re.sub(r'\s+', ' ', text.strip())
    
    #remove OCR garbage
    text = re.sub(r'[|\\/_~`]{2,}', '', text) 
    text = re.sub(r'[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ.,!?;:()"-]', '', text)  # Keep only letters, Vietnamese chars, basic punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    #too short or mostly symbols
    if len(text) < 2 or not re.search(r'[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', text):
        return ""
    
    return text.strip()

def extract_ocr_from_keyframes(keyframes_dir, output_dir):
    vie_language = check_vietnamese_support()

    for video_folder in os.listdir(keyframes_dir):
        video_path = os.path.join(keyframes_dir, video_folder)
        output_video_dir = os.path.join(output_dir, video_folder)
        os.makedirs(output_video_dir, exist_ok=True)
        
        for img_file in os.listdir(video_path):
            if img_file.endswith(('.jpg', '.png')):
                img_path = os.path.join(video_path, img_file)
                
                #extract text using Tesseract
                image = Image.open(img_path)
                ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
                
                ocr_configs = []
                if vie_language:
                    ocr_configs.extend([
                        '--oem 1 --psm 7 -l vie+eng',
                        '--oem 3 --psm 3 -l vie+eng', 
                        '--oem 3 --psm 6 -l vie',
                        '--oem 3 --psm 8 -l vie'
                    ])
                ocr_configs.extend([
                    '--oem 3 --psm 6 -l eng',
                    '--oem 3 --psm 3 -l eng'
                ])
                '''
                ocr_results = []
                for i, text in enumerate(ocr_data['text']):
                    conf = int(ocr_data['conf'][i])
                    if conf > 30 and text.strip():  # confidence > 30%
                        ocr_results.append({
                            "text": text.strip(),
                            "confidence": conf / 100.0
                        })
                
                #OCR data
                output_file = os.path.join(output_video_dir, f"{os.path.splitext(img_file)[0]}.json")
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump({"ocr_results": ocr_results}, f, indent=2, ensure_ascii=False)
                '''
                best_results = []
                best_confidence = 0
                best_config = ""
                all_results = []
                #run for each configuration
                for config in ocr_configs:
                    try:
                        #extract text using current config
                        ocr_data = pytesseract.image_to_data(
                            image, 
                            output_type=pytesseract.Output.DICT,
                            config=config
                        )
                        
                        #find the best results
                        current_results = []
                        total_conf = 0
                        valid_count = 0
                        current_text_blocks = []

                        for i, text in enumerate(ocr_data['text']):
                            conf = int(ocr_data['conf'][i])
                            if conf > 30 and text.strip():  # confidence > 30%
                                cleaned_text = simple_clean_text(text)
                                if cleaned_text:
                                    current_results.append({
                                        "text": cleaned_text,
                                        "confidence": conf / 100.0,
                                        "bbox": {
                                            "left": int(ocr_data['left'][i]),
                                            "top": int(ocr_data['top'][i]), 
                                            "width": int(ocr_data['width'][i]),
                                            "height": int(ocr_data['height'][i])
                                        }
                                    })
                                    current_text_blocks.append(cleaned_text)
                                    total_conf += conf
                                    valid_count += 1
                        
                        #average confidence
                        avg_conf = total_conf / valid_count if valid_count > 0 else 0
                        
                        #combined result
                        if current_text_blocks:
                            combine_config_text = " ".join(current_text_blocks)
                            all_results.append(combine_config_text)

                        #best results
                        if avg_conf > best_confidence and current_results:
                            best_confidence = avg_conf
                            best_results = current_results
                            best_config = config
                            
                    except Exception as config_error:
                        print(f"Config '{config}' failed: {config_error}")
                        continue

                #full_text for checking final result
                full_text = " ".join([result["text"] for result in best_results])
                
                #OCR results
                output_file = os.path.join(output_video_dir, f"{os.path.splitext(img_file)[0]}.json")
                ocr_output = {
                    "image_file": img_file,
                    "ocr_results": best_results,
                    "total_text_blocks": len(best_results),
                    "average_confidence": best_confidence / 100.0,
                    "full_text of best_result": full_text,
                    "all_results": all_results,
                }
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(ocr_output, f, indent=2, ensure_ascii=False)
                
                #print to terminal for checking
                if best_results:
                    if full_text:
                        sample = full_text[:80] + "..." if len(full_text) > 80 else full_text
                        print(f"{sample}")
                        print(f"Config: {best_config}")
                else:
                    print(f"{img_file}: No text detected")

if __name__ == '__main__':
    #KEYFRAMES_DIR = 'source/keyframes'
    KEYFRAMES_DIR = 'source/test_ocr'
    OUTPUT_DIR = 'source/ocr'
    extract_ocr_from_keyframes(KEYFRAMES_DIR, OUTPUT_DIR)