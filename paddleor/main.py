from fastapi import FastAPI, UploadFile, File, HTTPException
from paddleocr import PaddleOCR
import numpy as np
import cv2

app = FastAPI(title="PaddleOCR API")

# Initialize PaddleOCR engine (downloads model on first run)
ocr = PaddleOCR(use_angle_cls=True, lang='en')

@app.get("/")
def home():
    return {"status": "PaddleOCR service is running"}

@app.post("/ocr")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image file sent via HTTP request
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        # Run PaddleOCR inference
        result = ocr.ocr(img, cls=True)

        # Extract text and confidence scores
        extracted_data = []
        if result and result[0]:
            for line in result[0]:
                bbox, (text, confidence) = line
                extracted_data.append({
                    "text": text,
                    "confidence": float(confidence),
                    "box": bbox
                })

        return {"status": "success", "data": extracted_data}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))