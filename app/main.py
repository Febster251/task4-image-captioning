import io
import logging

import torch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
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


@app.get("/", response_class=HTMLResponse)
async def home():
    """Simple frontend: upload an image, see the generated caption, and view final BLEU scores."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Image Captioning API</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 700px; margin: 40px auto; padding: 0 20px; }
            h1 { color: #2C5F8A; }
            .card { border: 1px solid #ddd; border-radius: 8px; padding: 20px; margin-bottom: 20px; }
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #ddd; padding: 8px 12px; text-align: left; }
            th { background: #2C5F8A; color: white; }
            #result { margin-top: 15px; font-size: 1.1em; }
            button { background: #2C5F8A; color: white; border: none; padding: 8px 16px;
                    border-radius: 4px; cursor: pointer; }
        </style>
    </head>
    <body>
        <h1>Image Captioning API</h1>

        <div class="card">
            <h3>Try it</h3>
            <input type="file" id="fileInput" accept="image/*">
            <button onclick="generateCaption()">Generate Caption</button>
            <div id="result"></div>
        </div>

        <div class="card">
            <h3>Final BLEU Scores (Flickr8k test set, 810 images)</h3>
            <table>
                <tr><th>Metric</th><th>Score</th></tr>
                <tr><td>BLEU-1</td><td>0.570</td></tr>
                <tr><td>BLEU-2</td><td>0.380</td></tr>
                <tr><td>BLEU-3</td><td>0.237</td></tr>
                <tr><td>BLEU-4</td><td>0.153</td></tr>
                <tr><td>BLEU-4 (Beam Search, width=3)</td><td>0.181</td></tr>
            </table>
        </div>

        <script>
            async function generateCaption() {
                const fileInput = document.getElementById('fileInput');
                const resultDiv = document.getElementById('result');
                if (!fileInput.files.length) {
                    resultDiv.innerText = "Please choose an image first.";
                    return;
                }
                resultDiv.innerText = "Generating caption...";
                const formData = new FormData();
                formData.append("file", fileInput.files[0]);
                try {
                    const response = await fetch("/caption", { method: "POST", body: formData });
                    const data = await response.json();
                    resultDiv.innerText = response.ok
                        ? "Caption: " + data.caption
                        : "Error: " + (data.detail || "unknown error");
                } catch (err) {
                    resultDiv.innerText = "Error: " + err;
                }
            }
        </script>
    </body>
    </html>
    """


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