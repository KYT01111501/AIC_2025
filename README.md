**Project Structure:**
```bash
AIC_2025/
├── batch2
├── clip-features-32
├── data-staging
├── legacy
├── map-keyframes
├── media-info
├── source
│ ├── app.py
│ ├── build_index.py
│ ├── faiss_index.bin
│ ├── load_all_video_keyframes_info.py
│ ├── mapping.json
│ ├── mapping.py
│ ├── ocr_easyocr.py
│ ├── ocr_search.py
│ ├── ocr_tesseract.py
│ ├── ocr.py
│ ├── README.md
│ ├── requirements.txt
│ ├── search.py
│ └── transcript_search.py
├── .gitignore
```

**Project Pipeline:**
```
ocr_extract.py -> mapping.py -> build_index.py -> app.py
```