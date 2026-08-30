from io import BytesIO
import easyocr
from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image
from pydantic import BaseModel, HttpUrl
import requests


# 1. Define the Pydantic schema for the request payload
class ImageUrlRequest(BaseModel):
    file: HttpUrl


app = FastAPI()

# 2. Initialize the EasyOCR Reader
# Set the language(s) you need, e.g., ['en'] for English
# gpu=False runs on CPU; set gpu=True if CUDA is configured
reader = easyocr.Reader(["en"], gpu=False)


@app.post("/ocr")
async def extract_text_from_url(payload: ImageUrlRequest):
    try:
        # Download image from URL
        response = requests.get(str(payload.file), timeout=10)
        response.raise_for_status()

        # Open image using PIL and convert to NumPy array
        image = Image.open(BytesIO(response.content)).convert("RGB")
        image_np = np.array(image)

        # Extract text using EasyOCR
        # detail=0 returns only the detected text strings
        results = reader.readtext(image_np, detail=0)

        # Join lines with a newline character
        extracted_text = "\n".join(results)

        return {
            "success": True,
            "extracted_text": extracted_text.strip(),
            "detected_lines": results,
        }

    except requests.RequestException as e:
        raise HTTPException(
            status_code=400, detail=f"Failed to fetch image: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to process image: {str(e)}"
        )