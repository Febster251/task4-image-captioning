import logging
import os
import json

import torch
import matplotlib.pyplot as plt

import config
from src.utils import load_captions_txt
from src.dataset_split import split_dataset
from src.preprocessing import (
    grouping_captions_by_image,
    flatten_captions,
    build_vocabulary,
    get_max_length,
    encode_captions_for_split,
    save_vocabulary,
)
from src.caption_transforms import get_image_transform
from src.features import load_resnet_encoder, extract_and_cache_features
from src.train import train_decoder
from src.decoder import Caption_decoder
from src.evaluate import evaluate_bleu, compare_decoding_strategies

logger = logging.getLogger(__name__)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # ------- Step 1: Dataset Preparation -------
    logger.info("Step 1: Loading and validating the dataset...")
    df = load_captions_txt()

    logger.info("Step 1: Grouping captions by image filename...")
    grouped = grouping_captions_by_image(df)

    logger.info("Step 1: Splitting the data into train/val/test...")
    train_ids, val_ids, test_ids = split_dataset(grouped)
    logger.info(
        f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}"
    )

    # ------- Step 2: Caption Preprocessing -------
    logger.info("Step 2: Building vocabulary from TRAINING captions only...")
    train_captions = flatten_captions(train_ids, grouped)
    word2idx, idx2word = build_vocabulary(train_captions)
    save_vocabulary(word2idx, path=config.vocab_path)

    logger.info("Step 2: Computing max caption length from TRAINING captions only...")
    max_len = get_max_length(train_captions)

    logger.info("Step 2: Encoding captions for all three splits...")
    train_encoded = encode_captions_for_split(train_ids, grouped, word2idx, max_len)
    val_encoded = encode_captions_for_split(val_ids, grouped, word2idx, max_len)
    test_encoded = encode_captions_for_split(test_ids, grouped, word2idx, max_len)

    # ------- Step 3: Image Feature Extraction (CNN Encoder) -------
    logger.info("Step 3: Extracting and caching ResNet50 features for all images...")
    resnet = load_resnet_encoder(device)
    transform = get_image_transform()
    all_filenames = list(grouped.keys())
    features_dict = extract_and_cache_features(
        filenames=all_filenames,
        images_dir=config.Images_dir,
        resnet=resnet,
        transform=transform,
        device=device,
        save_path=config.features_path,
    )

    # ------- Step 4 & 5: Decoder + Training -------
    logger.info("Step 4/5: Training the decoder...")
    train_losses, val_losses = train_decoder(
        train_filenames=train_ids,
        val_filenames=val_ids,
        train_encoded=train_encoded,
        val_encoded=val_encoded,
        features_dict=features_dict,
        word2idx=word2idx,
        device=device,
    )

    os.makedirs(config.reports_dir, exist_ok=True)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.savefig(f"{config.reports_dir}/loss_curve.png")
    plt.show()
    
    # ------- Save hyperparameters needed to rebuild the decoder at inference time -------
    model_config = {
        "vocab_size": len(word2idx),
        "embedding_dim": config.Embed_dim,
        "hidden_dim": config.Hidden_dim,
        "feature_dim": config.Feature_dim,
        "max_len": max_len,
    }
    with open(config.model_config_path, "w", encoding="utf-8") as f:
        json.dump(model_config, f)
    logger.info(f"Saved model config to {config.model_config_path}")

    # ------- Step 6: Caption Generation & Evaluation -------
    logger.info("Step 6: Loading best checkpoint and evaluating on the TEST set...")
    eval_decoder = Caption_decoder(
        vocab_size=len(word2idx),
        embedding_dim=config.Embed_dim,
        hidden_dim=config.Hidden_dim,
        feature_dim=config.Feature_dim,
    ).to(device)
    eval_decoder.load_state_dict(torch.load(config.checkpoint_path, map_location=device))
    eval_decoder.eval()

    results, generated_captions = evaluate_bleu(
        filenames=test_ids,
        features_dict=features_dict,
        grouped=grouped,
        decoder=eval_decoder,
        word2idx=word2idx,
        idx2word=idx2word,
        max_len=max_len,
        device=device,
    )
    logger.info(f"Test set BLEU results: {results}")

    # ------- Step 6 (cont.): Compare greedy vs beam search, collect samples for Q2/Q3 -------
    logger.info("Step 6: Comparing greedy vs beam search decoding on the TEST set...")
    decoding_comparison = compare_decoding_strategies(
        filenames=test_ids,
        features_dict=features_dict,
        grouped=grouped,
        decoder=eval_decoder,
        word2idx=word2idx,
        idx2word=idx2word,
        max_len=max_len,
        device=device,
    )
    avg_greedy_bleu4 = sum(r["greedy_bleu4"] for r in decoding_comparison) / len(decoding_comparison)
    avg_beam_bleu4 = sum(r["beam_bleu4"] for r in decoding_comparison) / len(decoding_comparison)
    logger.info(f"Avg BLEU-4 — greedy: {avg_greedy_bleu4:.4f} | beam: {avg_beam_bleu4:.4f}")

    logger.info("=== 5 GOOD captions (highest BLEU-4) ===")
    for r in decoding_comparison[:5]:
        logger.info(f"{r['filename']} | generated: {r['greedy_caption']} | ref: {r['references'][0]}")

    logger.info("=== 5 POOR captions (lowest BLEU-4) ===")
    for r in decoding_comparison[-5:]:
        logger.info(f"{r['filename']} | generated: {r['greedy_caption']} | ref: {r['references'][0]}")
    
    return {
        "results": results,
        "generated_captions": generated_captions,
        "decoding_comparison": decoding_comparison,
        "avg_greedy_bleu4": avg_greedy_bleu4,
        "avg_beam_bleu4": avg_beam_bleu4,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "test_ids": test_ids,
        "grouped": grouped,
    }

if __name__ == "__main__":
    main()