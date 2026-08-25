import torch 
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from src.utils import logger
from src.caption_dataset import CaptionDataset
from src.decoder import Caption_decoder

def train_decoder(train_filenames, val_filenames, train_encoded, val_encoded, features_dict, word2idx, device):
    """
    Train the LSTM decoder using teacher forcing, tracking train/val loss
    per epoch, and saving the checkpoint with the lowest validation loss.
    """
    train_dataset = CaptionDataset(train_filenames, train_encoded, features_dict)
    val_dataset = CaptionDataset(val_filenames, val_encoded, features_dict)
    
    train_loader = DataLoader(train_dataset, batch_size = config.Batch_size, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = config.Batch_size, shuffle = False)
    
    decoder = Caption_decoder(
        vocab_size = len(word2idx),
        embedding_dim = config.Embed_dim,
        hidden_dim = config.Hidden_dim,
        feature_dim = config.Feature_dim
    ).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index = word2idx["<pad>"])
    optimizer = torch.optim.Adam(decoder.parameters(), lr = config.Learning_rate)
    
    best_val_loss = float("inf")
    train_losses, val_losses = [], []
    
    for epoch in range(config.Num_epochs):
        #----- training phase -----
        decoder.train()
        total_train_loss = 0
        
        for image_features, input_captions, target_captions in train_loader:
            image_features = image_features.to(device)
            input_captions = input_captions.to(device)
            target_captions = target_captions.to(device)
            
            optimizer.zero_grad()
            outputs = decoder(image_features, input_captions)
            
            # reshape for CrossEntropyLoss: (batch*seq_len, vocab_size)
            loss = criterion(
                outputs.reshape(-1, outputs.shape[-1]),
                target_captions.reshape(-1)
            )
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # ------ Validation Phase -------
        decoder.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for image_features, input_captions, target_captions in val_loader:
                image_features = image_features.to(device)
                input_captions = input_captions.to(device)
                target_captions = target_captions.to(device)
                
                outputs = decoder(image_features, input_captions)
                loss = criterion(
                    outputs.reshape(-1, outputs.shape[-1]),
                    target_captions.reshape(-1)
                )
                total_val_loss += loss.item()
            
        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        logger.info(f"Epoch {epoch+1} / {config.Num_epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {avg_val_loss:.4f}")
        
        # ------ Save Best checkpoint -----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(decoder.state_dict(), config.checkpoint_path)
            logger.info(f"New best val loss {best_val_loss:.4f} - checkpoint saved")
    
    return train_losses, val_losses
