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
    known_captions_path=config.known_captions_path,
)
logger.info(f"Loaded captioning model on {device}")


@app.get("/", response_class=HTMLResponse)
async def home():
    """Simple frontend: preview the image, show its actual (reference) caption
    if known, then show the model's predicted caption, and final BLEU scores."""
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
            #preview { max-width: 100%; max-height: 300px; margin-top: 10px; border-radius: 6px; display: none; }
            #result p { margin: 6px 0; }
            #result b { color: #2C5F8A; }
            button { background: #2C5F8A; color: white; border: none; padding: 8px 16px;
                     border-radius: 4px; cursor: pointer; margin-top: 10px; }
        </style>
    </head>
    <body>
        <h1>Image Captioning API</h1>

        <div class="card">
            <h3>Try it</h3>
            <input type="file" id="fileInput" accept="image/*" onchange="previewImage()">
            <img id="preview">
            <br>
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
            function previewImage() {
                const fileInput = document.getElementById('fileInput');
                const preview = document.getElementById('preview');
                if (fileInput.files.length) {
                    preview.src = URL.createObjectURL(fileInput.files[0]);
                    preview.style.display = "block";
                } else {
                    preview.style.display = "none";
                }
            }

            async function generateCaption() {
                const fileInput = document.getElementById('fileInput');
                const resultDiv = document.getElementById('result');

                if (!fileInput.files.length) {
                    resultDiv.innerHTML = "<p>Please choose an image first.</p>";
                    return;
                }

                resultDiv.innerHTML = "<p>Generating caption...</p>";

                const formData = new FormData();
                formData.append("file", fileInput.files[0]);

                try {
                    const response = await fetch("/caption", { method: "POST", body: formData });
                    const data = await response.json();

                    if (!response.ok) {
                        resultDiv.innerHTML = "<p>Error: " + (data.detail || "unknown error") + "</p>";
                        return;
                    }

                    const actualLine = data.actual_captions && data.actual_captions.length
                        ? data.actual_captions[0]
                        : "(not available — this image is not in the labeled dataset)";

                    resultDiv.innerHTML =
                        "<p><b>Actual caption:</b> " + actualLine + "</p>" +
                        "<p><b>Predicted caption:</b> " + data.caption + "</p>";
                } catch (err) {
                    resultDiv.innerHTML = "<p>Error: " + err + "</p>";
                }
            }
        </script>
    </body>
    </html>
    """


@app.post("/caption", response_model=CaptionResponse)
async def caption(file: UploadFile = File(...)):
    """Accept an uploaded image, return a generated caption + real caption if known."""
    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    caption_text = caption_image(image, artifacts, device)

    # Automatically look up the real caption(s) if this filename matches a known Flickr8k image
    actual_captions = artifacts["known_captions"].get(file.filename)

    return CaptionResponse(caption=caption_text, actual_captions=actual_captions)