from torchvision import transforms

#------- The exact image preprocessing used for both training and serving -------
def get_image_transform():
    """
    Returns the resize + normalize pipeline used to prepare every image
    before it goes into ResNet50. This exact same transform must be used
    at inference time (app/inference.py) to avoid train/serve mismatch.
    """
    return transforms.Compose([
        transforms.Resize((224,224)),      # ResNet50 expects 224x224 input
        transforms.ToTensor(),                  # converts image to a PyTorch tensor, scales pixels to [0, 1]
        transforms.Normalize(                   # ImageNet mean/std — ResNet50 was pretrained expecting this
            mean = [0.485, 0.456, 0.406],
            std = [0.229, 0.224, 0.225]
        )
    ])
