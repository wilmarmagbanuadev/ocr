from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, HttpUrl
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image
import cv2
import numpy as np
import io
import httpx

app = FastAPI(title="On-Premise Tesseract v5 OCR Engine")

class UrlRequest(BaseModel):
    file: HttpUrl

def preprocess_image(pil_img: Image.Image) -> Image.Image:
    """Pre-process image with OpenCV to boost Tesseract v5 accuracy."""
    img_np = np.array(pil_img)
    
    if len(img_np.shape) == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_np

    processed = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return Image.fromarray(processed)

def process_file_bytes(contents: bytes, filename: str):
    """Core OCR logic for raw bytes."""
    filename = filename.lower()
    results = []

    # Handle PDFs
    if filename.endswith(".pdf"):
        images = convert_from_bytes(contents)
        for page_num, img in enumerate(images, start=1):
            clean_img = preprocess_image(img)
            text = pytesseract.image_to_string(clean_img, config='--oem 1 --psm 3')
            results.append({"page": page_num, "text": text.strip()})
    
    # Handle Images (PNG, JPG, WEBP, etc.)
    else:
        try:
            img = Image.open(io.BytesIO(contents)).convert('RGB')
            clean_img = preprocess_image(img)
            text = pytesseract.image_to_string(clean_img, config='--oem 1 --psm 3')
            results.append({"page": 1, "text": text.strip()})
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

    full_text = "\n\n".join([r["text"] for r in results])
    return {
        "filename": filename,
        "total_pages": len(results),
        "full_text": full_text,
        "pages": results
    }

@app.get("/health")
def health_check():
    version = pytesseract.get_tesseract_version()
    return {"status": "ok", "tesseract_version": str(version)}

# --- ENDPOINT 1: JSON Body with URL ---
@app.post("/v1/ocr/url")
async def process_url(payload: UrlRequest):
    url_str = str(payload.file)
    
    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
        try:
            response = await client.get(url_str)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=400, detail=f"Failed to download image from URL: {str(exc)}")

    # Extract pseudo filename from URL path to check extension
    filename = url_str.split('?')[0].split('/')[-1] or "downloaded_file.png"
    return process_file_bytes(response.content, filename)

# --- ENDPOINT 2: Direct File Upload ---
@app.post("/v1/ocr")
async def process_file(file: UploadFile = File(...)):
    contents = await file.read()
    return process_file_bytes(contents, file.filename)