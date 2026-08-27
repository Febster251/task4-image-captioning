import json
import torch
from PIL import Image

from src.decoder import Caption_decoder
from src.caption_transforms import get_image_transform
from src.features import load_resnet_encoder
from src.preprocessing import load_vocabulary
from src.evaluate import generate_caption


def load_inference_artifacts(model_config_path, vocab_path, checkpoint_path, device, known_captions_path=None):
    """
    Load everything needed to caption an image: the trained decoder
    (rebuilt using the exact training-time hyperparameters), the
    vocabulary, the frozen ResNet50 encoder, the shared image
    transform, and (optionally) a lookup of known real captions for
    images that belong to the training/validation/test dataset.
    Called ONCE at FastAPI startup — not per request.
    """
    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    word2idx, idx2word = load_vocabulary(vocab_path)

    decoder = Caption_decoder(
        vocab_size=model_config["vocab_size"],
        embedding_dim=model_config["embedding_dim"],
        hidden_dim=model_config["hidden_dim"],
        feature_dim=model_config["feature_dim"],
    ).to(device)
    decoder.load_state_dict(torch.load(checkpoint_path, map_location=device))
    decoder.eval()

    resnet = load_resnet_encoder(device)
    transform = get_image_transform()  # SAME transform used in training

    # Optional: known reference captions, for filenames that match Flickr8k images
    known_captions = {}
    if known_captions_path:
        try:
            with open(known_captions_path, "r", encoding="utf-8") as f:
                known_captions = json.load(f)
        except FileNotFoundError:
            pass

    return {
        "decoder": decoder,
        "resnet": resnet,
        "transform": transform,
        "word2idx": word2idx,
        "idx2word": idx2word,
        "max_len": model_config["max_len"],
        "known_captions": known_captions,
    }


def caption_image(image: Image.Image, artifacts, device):
    """
    Run one uploaded image through the training-time preprocessing +
    frozen ResNet50 encoder, then greedily decode a caption.
    """
    image = image.convert("RGB")
    image_tensor = artifacts["transform"](image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = artifacts["resnet"](image_tensor)
    features = features.squeeze().cpu()

    caption = generate_caption(
        image_features=features,
        decoder=artifacts["decoder"],
        word2idx=artifacts["word2idx"],
        idx2word=artifacts["idx2word"],
        max_len=artifacts["max_len"],
        device=device,
    )
    return caption