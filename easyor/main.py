from io import BytesIO
from typing import List
import easyocr
from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image
from pydantic import BaseModel, HttpUrl
import requests


# 1. Define Pydantic schemas
class ImageUrlRequest(BaseModel):
    file: HttpUrl


class MultiImageUrlRequest(BaseModel):
    files: List[HttpUrl]


app = FastAPI()

# 2. Initialize the EasyOCR Reader
reader = easyocr.Reader(["en"], gpu=False)


# Existing single-image endpoint
@app.post("/ocr")
async def extract_text_from_url(payload: ImageUrlRequest):
    try:
        response = requests.get(str(payload.file), timeout=10)
        response.raise_for_status()

        image = Image.open(BytesIO(response.content)).convert("RGB")
        image_np = np.array(image)

        results = reader.readtext(image_np, detail=0)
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


# New endpoint for processing multiple images at once
@app.post("/ocr-many")
async def extract_text_from_many_urls(payload: MultiImageUrlRequest):
    processed_results = []

    for url in payload.files:
        url_str = str(url)
        try:
            response = requests.get(url_str, timeout=10)
            response.raise_for_status()

            image = Image.open(BytesIO(response.content)).convert("RGB")
            image_np = np.array(image)

            results = reader.readtext(image_np, detail=0)
            extracted_text = "\n".join(results)

            processed_results.append(
                {
                    "url": url_str,
                    "success": True,
                    "extracted_text": extracted_text.strip(),
                    "detected_lines": results,
                }
            )

        except Exception as e:
            # Capture errors per URL so one failure doesn't crash the entire list
            processed_results.append(
                {"url": url_str, "success": False, "error": str(e)}
            )

    return {"total_processed": len(processed_results), "results": processed_results}