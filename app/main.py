import io
import logging

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError

import config
from app.inference import load_inference_artifacts, caption_image
from app.schemas import CaptionResponse

logger = logging.getLogger(__name__)

app = FastAPI(title="Image Captioning API")

# ------- Load model, vocab, encoder ONCE at module level -------
device = "cuda" if torch.cuda.is_available() else "cpu"
artifacts = load_inference_artifacts(
    model_config_path=config.model_config_path,
    vocab_path=config.vocab_path,
    checkpoint_path=config.checkpoint_path,
    device=device,
)
logger.info(f"Loaded captioning model on {device}")


@app.post("/caption", response_model=CaptionResponse)
async def caption(file: UploadFile = File(...)):
    """Accept an uploaded image, return a generated caption as JSON."""
    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    caption_text = caption_image(image, artifacts, device)
    return CaptionResponse(caption=caption_text)