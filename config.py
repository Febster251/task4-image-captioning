from pathlib import Path

#------- Paths ------
Data_dir = Path("data")
Images_dir = Data_dir / "Images"
Captions_file = Data_dir / "captions.txt"
vocab_path = "models/vocab.json"
features_path = "models/features.pt"
reports_dir = "reports"
model_config_path = "models/config.json"
known_captions_path = "models/known_captions.json"

#------ Expected Images count ------
Expected_Img_count = 8091     # Flickr8k has 8,091 unique images

#------ Logging ------
Log_level = "INFO"
Log_Format = "%(name)s, %(asctime)s, %(levelname)s, %(message)s"

#------- Model Hyperparameters -------
Embed_dim = 256
Hidden_dim = 512
Feature_dim = 2048

#------- Training Hyperparameters ---------
Batch_size = 64
Num_epochs = 20
Learning_rate = 3e-4
checkpoint_path = "models/decoder_best.pt"

