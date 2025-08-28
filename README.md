**Project Structure:**
```bash
AIC_2025/
├── clip-features-32/
├── map-keyframes/
├── media-info/
├── source/
│   ├── keyframes/
│   ├── objects/
│   ├── ocr/
│   └── video/
├── app.py
├── build_index.py
├── mapping.py
├── ocr_easyocr.py         # EASYOCR (main method of OCR)
├── ocr_tesseract.py       # TESSERACT for OCR (not better enough)
├── search.py
├── requirements.txt
```

**Project Pipeline:**
```
ocr_extract.py -> mapping.py -> build_index.py -> app.py
```