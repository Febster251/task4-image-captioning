import torch 
import torch.nn as nn

class Caption_decoder(nn.Module):
    """
    LSTM decoder that generates captions word-by-word, conditioned on
    an image's CNN feature vector. The image features are projected
    and used to initialize the LSTM's hidden state, so every word
    prediction is influenced by what's in the image.
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, feature_dim = 2048):
        """
        Args:
            vocab_size: number of words in the vocabulary (e.g. 7990).
            embed_dim: size of each word's embedding vector (e.g. 256).
            hidden_dim: size of the LSTM's hidden state (e.g. 512).
            feature_dim: size of the incoming image feature vector (2048 for ResNet50).
        """
        super().__init__()
        
        # turns a 2048-dim image feature vector into hidden_dim numbers,
        # so it can be used as the LSTM's starting hidden state
        self.feature_projection = nn.Linear(feature_dim, hidden_dim)
        
        
        # turns a word index into a learned embed_dim-sized vector
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        
        # the actual sequence model: processes one word at a time,
        # keeping a running hidden state across steps
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first = True)
        
        
        # turns the LSTM's output at each step into a score for every
        # word in the vocabulary
        self.fc_out = nn.Linear(hidden_dim, vocab_size)
        
        
    def forward(self, image_features, captions):
        """
        Args:
            image_features: tensor of shape (batch_size, 2048).
            captions: tensor of shape (batch_size, seq_len) — integer word indices,
                    including <start> but NOT the final <end>/<pad> position
                    being predicted (we predict one word ahead).
        """
        # project image features into the LSTM's expected hidden state shape
        h0 = self.feature_projection(image_features).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        
        # convert word indices into embedding vectors
        embedded_captions = self.embedding(captions)
        
        # run the whole sequence through the LSTM at once (teacher forcing:
        # every real word is fed in, regardless of what the model would predict)
        lstm_out, _ = self.lstm(embedded_captions, (h0, c0))
        
        # convert each step's LSTM output into vocabulary-sized scores
        outputs = self.fc_out(lstm_out)
        
        return outputs