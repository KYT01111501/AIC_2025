**Project Structure:**
```bash
AIC_2025/
.
├── clip-features-32
├── data-staging
│ ├── audio
│ ├── audio-chunk-timestamps
│ └── transcripts
├── legacy
├── map-keyframes
├── media-info
├── source
│ ├── keyframes
│ ├── objects
│ ├── ocr
│ └── video
├── .gitignore
├── app.py
├── build_index.py
├── faiss_index.bin
├── load_all_video_keyframes_info.py
├── mapping.json
├── mapping.py
├── ocr_easyocr.py
├── ocr_search.py
├── ocr_tesseract.py
├── ocr.py
├── README.md
├── requirements.txt
├── search.py
└── transcript_search.py
```

**Project Pipeline:**
```
ocr_extract.py -> mapping.py -> build_index.py -> app.py
```