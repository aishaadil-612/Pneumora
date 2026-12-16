====================================================================
  PNEUMORA — Explainable AI Pneumonia Detection System
  Standalone Windows 64-bit Edition (Offline / CD-Ready)
====================================================================

OVERVIEW
--------
Pneumora is an AI-assisted chest radiograph (X-ray) screening and
Explainable AI (Grad-CAM) decision-support application powered by a
fine-tuned EfficientNetB0 deep learning model.

This package is 100% self-contained and runs completely offline on
Windows 10/11 (64-bit). No Python, Node.js, VS Code, or internet
connection is required.

CONTENTS OF THIS CD / FOLDER
----------------------------
1. Pneumora.exe                 - Standalone Windows 64-bit executable (~425.6 MB)
                                  Contains the FastAPI AI backend, TensorFlow/Keras
                                  runtime, trained EfficientNetB0 model
                                  (pneumonia_efficientnetb0_finetuned.keras),
                                  Grad-CAM engine, and Next.js web interface.
2. Source_Code\                 - Complete clean source code (Python ML/FastAPI
                                  backend, Next.js frontend, Grad-CAM pipeline,
                                  packaging scripts, plots, and model weights).
                                  Excludes node_modules, caches, and 1.2 GB dataset.
3. Pneumora_Project_Report.docx - Final project report document.
4. synopsis.docx                - Project synopsis document.
5. Sample_X-Rays\               - Optional sample chest X-rays (Normal & Pneumonia)
                                  for quick drag-and-drop upload demonstration.
6. README.txt                   - This instruction guide.

HOW TO RUN
----------
1. Insert the CD (or copy the folder to any drive).
2. Double-click Pneumora.exe.
   - Note: On first launch from a CD/DVD drive, Windows unpacks the
     bundled runtime into a temporary folder (%TEMP%). Please wait
     15-40 seconds for the model to initialize.
3. A console window will display startup progress:
     [1/3] Starting Frontend UI server on http://localhost:3000 ...
     [2/3] Loading TensorFlow & EfficientNetB0 model...
     [3/3] Starting FastAPI AI Engine on http://localhost:8000 ...
     [Ready] Opening Pneumora UI in browser: http://localhost:3000
4. Your default web browser (Edge / Chrome) will automatically open
   the Pneumora application at http://localhost:3000.
5. Keep the Pneumora console window open while using the app.
   Close the console window (or press Ctrl+C) when finished.

FEATURES INCLUDED
-----------------
- Overview Page (/)          : System architecture, 3D interactive lung
                               visualization, and evaluation metrics.
- Clinical Analyzer (/analyze):
    * Upload any PNG/JPEG chest X-ray (or use Sample_X-Rays\ or the
      5 built-in benchmark test samples).
    * Instant classification (NORMAL vs. PNEUMONIA) + confidence score.
    * Grad-CAM saliency heatmap & overlay visualization.
    * Anatomical localization (hemithorax, zone, peak coordinates) &
      clinical triage rationale.
    * Structured PDF Diagnostic Report export (prompts for Patient Name).
- Model Insights (/insights) : Stage 1 & Stage 2 training curves,
                               confusion matrix, and ROC-AUC curve.

TROUBLESHOOTING
---------------
- Windows SmartScreen prompt: If Windows warns "Windows protected your PC",
  click "More info" -> "Run anyway".
- Port already in use: Pneumora uses localhost ports 3000 and 8000. Close
  any other dev servers using ports 3000 or 8000 before launching.
- Antivirus scan delay: First run on a new PC may take extra seconds while
  Windows Defender scans the executable.
- Read-only CD compatibility: All temporary runtime files and Keras caches
  are automatically written to %LOCALAPPDATA%\PneumoraRuntime and %TEMP%,
  never to the CD drive.

CLINICAL DISCLAIMER
-------------------
This software is an educational and research prototype developed for a
final-year engineering project. It is NOT a certified medical device and
must NOT be used as a substitute for professional medical diagnosis.
====================================================================
