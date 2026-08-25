import torch 
from torch.utils.data import Dataset


class CaptionDataset(Dataset):
    """
    Flattens {filename: [caption1, caption2, ...]} into individual
    (image_features, caption) training pairs — one entry per caption,
    not per image, since each of an image's 5 captions is a separate
    training example sharing the same image features.
    """
    def __init__(self, filenames, encoded_captions, features_dict):
        self.pairs = []
        
        for filename in filenames:
            for caption in encoded_captions[filename]:
                self.pairs.append((filename, caption))
        
        self.features_dict = features_dict
        
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        filename, caption = self.pairs[idx]
        
        image_features = self.features_dict[filename]
        caption_tensor = torch.tensor(caption, dtype = torch.long)
        
        #input = everything except the last token
        #target = everything except the first token (shifted by one)
        input_caption = caption_tensor[:-1]
        target_caption = caption_tensor[1:]
        
        return image_features, input_caption, target_caption