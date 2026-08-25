import time
import torch
from PIL import Image
from pathlib import Path
import torchvision.models as models
from src.caption_transforms import get_image_transform
from src.utils import logger


#------- Load a frozen, pretrained ResNet50 for feature extraction -------
def load_resnet_encoder(device):
    """
    Load ResNet50 pretrained on ImageNet, remove its final classification
    layer, and freeze all weights (we only use it to extract features,
    never train it).
    """
    resnet = models.resnet50(weights = models.ResNet50_Weights.IMAGENET1K_V2)
    resnet = torch.nn.Sequential(*list(resnet.children())[:-1])
    
    for param in resnet.parameters():
        param.requires_grad = False
        
    resnet = resnet.to(device)
    resnet.eval()
    
    logger.info(f"Loaded frozen ResNet50 encoder on {device}")
    
    return resnet



#------- Extract a feature vector for a single image -------
def extract_features(image_path, resnet, transform, device):
    """
    Load an image, apply the standard transform, and run it through
    the frozen ResNet50 to get a feature vector.
    """
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        features = resnet(image_tensor)
        
    return features.squeeze().cpu()



#------- Extract and cache features for a list of image filenames -------
def extract_and_cache_features(filenames:list, images_dir:Path, resnet,
                            transform, device, save_path = "models/features.pt"):
    """
    Run every image through the frozen ResNet50 encoder once, and save
    all resulting feature vectors to a single file on disk. This avoids
    recomputing CNN features on every training epoch.
    """
    features_dict = {}
    start_time = time.time()
    
    for i, filename in enumerate(filenames):
        image_path = images_dir/filename
        features = extract_features(image_path, resnet, transform, device)
        features_dict[filename] = features
        
        if (i+1) % 500 == 0:
            logger.info(f"Processed {i+1}/{len(filenames)} images...")
        
    elapsed_time = time.time() - start_time
    logger.info(f"Feature Extraction for {len(filenames)} images took {elapsed_time:.2f} seconds")
        
    torch.save(features_dict, save_path)
    logger.info(f"Saved cached features to {save_path}")
        
    return features_dict