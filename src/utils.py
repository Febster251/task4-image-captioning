import config
import logging


#------- Setting Logging Configuration -------
def setup_logging():
    """
    Configure the root logger using level/format from config.py,
    and return a logger scoped to this module.
    """
    logging.basicConfig(
        level = getattr(logging, config.Log_level),
        format = config.Log_Format
    )
    return logging.getLogger(__name__)

logger = setup_logging()



#------- Validating Captions and Images Files -------
def validate_file():
    """
    Check that the captions file and image folder exist, and that the
    image count roughly matches what's expected.
    """
    if not config.Captions_file.exists():
        raise FileNotFoundError (f"Captions File Not found at: {config.Captions_file}")
    logger.info(f"File Found at {config.Captions_file}")
    
    if not config.Images_dir.exists():
        raise FileNotFoundError (f"Images File Not found at: {config.Images_dir} ")

    Images_filename = list(config.Images_dir.glob("*.jpg"))
    logger.info(f"Found {len(Images_filename)} Image Files in {config.Images_dir}")
    
    if len(Images_filename) != config.Expected_Img_count:
        logger.warning(
            f"Expected {config.Expected_Img_count} Images," 
            f"Found {len(Images_filename)} Images"
            )



#------- Load Caption.txt -------
def load_captions_txt():
    """
    Validate the dataset, then load captions.txt into a DataFrame.
    Reads the file manually, since caption text contains commas that 
    would otherwise be misread as extra columns.
    """
    import pandas as pd
    validate_file()
    
    try:
        with open(config.Captions_file, "r", encoding = "UTF-8") as f:
            lines = f.readlines()
    except OSError as e:
        logger.error(f"Failed to read {config.Captions_file}:{e}")
        raise
    
    rows = []
    for line in lines[1:]:
        Images, Captions = line.strip().split(",",1)
        rows.append({"Images":Images, "Captions":Captions})
        
    df = pd.DataFrame(rows)
    logger.info(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
        
    return df
    
