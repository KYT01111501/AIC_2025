**Project Structure:**
```bash
Project
├── __pycache__/
├── .vscode/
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
├── faiss_index.bin
├── mapping.json
├── mapping.py
└── search.py
```

**Project Pipeline**
  - mapping.py -> build_index.py -> app.py

**Folder Details:**
- `source/ocr/`: OCR text extraction results JSON