import re
import json
import logging
import pandas as pd
from collections import Counter

logger = logging.getLogger(__name__)


#------- Grouping Captions By Image Filename -------
def grouping_captions_by_image(df: pd.DataFrame):
    """
    Group the captions DataFrame into a dictionary mapping each
    unique image filename to its list of 5 captions.
    """
    Grouped_Captions = df.groupby('Images')['Captions'].apply(list).to_dict()
    logger.info(f"Grouped {df.shape[0]} rows by {len(Grouped_Captions)} unique images")

    return Grouped_Captions


#------- Collect the captions belonging to one split -------
def flatten_captions(filenames: list, grouped: dict):
    """
    Return a flat list of every caption belonging to the given filenames.

    FIX 4: this exists so build_vocabulary and get_max_length can be given
    the TRAINING captions only. Previously they were called on every caption
    in the dataset (grouped.values()), which let val/test data influence the
    vocabulary and the sequence length — the same leakage as fitting a
    TF-IDF vectorizer on the full dataset.
    """
    captions = []
    for filename in filenames:
        captions.extend(grouped[filename])

    logger.info(f"Flattened {len(captions)} captions from {len(filenames)} images")
    return captions


#------- Caption Preprocessing -------
def clean_tokenize_text(caption: str):
    """
    Lowercase the caption, strip punctuation, and split it into a list
    of word tokens. Stopwords are deliberately kept (unlike Task 3),
    since generating grammatically correct sentences requires them.
    """
    caption = caption.lower()
    caption = re.sub(r"[^a-z0-9\s]", "", caption)
    tokens = caption.split()

    return tokens


#------- Building the Vocabulary -------
def build_vocabulary(train_caption: list[str]):
    """
    Build a word-to-index and index-to-word vocabulary from training
    captions ONLY (never val/test — same leakage principle as Task 3's
    TF-IDF vectorizer). Every word that appears is kept, regardless of
    frequency — no word is mapped to <unk>.
    """
    word_count = Counter()
    for caption in train_caption:
        tokens = clean_tokenize_text(caption)
        word_count.update(tokens)

    #===== special tokens always come first, at fixed indices =====
    special_tokens = ['<pad>', '<start>', '<end>', '<unk>']

    vocab_words = list(word_count.keys())

    all_tokens = special_tokens + sorted(vocab_words)

    word2idx = {word: idx for idx, word in enumerate(all_tokens)}
    idx2word = {idx: word for word, idx in word2idx.items()}

    logger.info(f"Built Vocabulary: {len(word2idx)} total tokens, "
                f"{len(vocab_words)} real words + {len(special_tokens)} special tokens"
                )

    return word2idx, idx2word


#------- Checking the maximum length -------
def get_max_length(train_caption, percentile: int = 95):
    """
    Find the caption length (in tokens) that covers `percentile` of the
    training set, plus 2 extra slots for <start> and <end>. This becomes
    the fixed sequence length every caption gets padded to.

    Using the true maximum instead of a percentile is wasteful: the median
    Flickr8k caption is around 11 tokens but a handful exceed 30, so padding
    every sequence to the longest one means most of every batch is <pad>.
    Those positions are masked out of the loss anyway, so it is compute spent
    on nothing. The longest ~5% of captions get truncated instead.
    """
    lengths = sorted(len(clean_tokenize_text(c)) for c in train_caption)

    # simple percentile without pulling in numpy
    index = int(len(lengths) * percentile / 100)
    index = min(index, len(lengths) - 1)
    max_len = lengths[index]

    logger.info(f"max_len = {max_len + 2} "
                f"(p{percentile} of train caption lengths = {max_len}, +2 for <start>/<end>; "
                f"true max was {lengths[-1]})")

    return max_len + 2      # +2 for <start> and <end>


#------- Caption into Padded Integer Sequence -------
def encode_caption(captions: str, word2idx, max_len: int):
    """
    Convert a caption into a fixed-length list of integers: <start> +
    word indices (unknown words map to <unk>) + <end>, padded with
    <pad> up to max_len.

    FIX 13: max_len is now a required argument. It used to default to 38,
    hardcoded, while get_max_length() also computed a value — if the two
    ever disagreed you would get a silent mismatch or a shape error.
    There is now one source of truth: whatever get_max_length returns.
    """
    tokens = clean_tokenize_text(captions)

    # FIX 6: truncate the WORDS, then always append <end>.
    # The old code built the full sequence and then did `sequence[:max_len]`,
    # which chops off <end> on any caption at or over the limit. Those
    # examples then teach the model nothing about when to stop, which shows
    # up at inference as captions that run on until max_len.
    # -2 leaves room for <start> and <end>.
    tokens = tokens[:max_len - 2]

    sequence = [word2idx["<start>"]]

    for token in tokens:
        sequence.append(word2idx.get(token, word2idx["<unk>"]))
    sequence.append(word2idx["<end>"])

    if len(sequence) < max_len:
        sequence += [word2idx["<pad>"]] * (max_len - len(sequence))

    return sequence


#------- Encode all captions for a set of image filenames -------
def encode_captions_for_split(filenames: list, grouped: dict, word2idx, max_len: int):
    """
    Convert every caption belonging to the given filenames into padded
    integer sequences, keeping them organized by filename.
    """
    encoded = {}
    for filename in filenames:
        caption = grouped[filename]
        encoded[filename] = [encode_caption(c, word2idx, max_len) for c in caption]

    logger.info(f"Encoded captions for {len(encoded)} images")
    return encoded


#------- Tokenize reference captions for BLEU -------
def tokenize_references(filenames: list, grouped: dict):
    """
    Return {filename: [[token, ...], [token, ...], ...]} — the 5 reference
    captions per image, tokenized with the SAME function used on the model's
    own output.

    FIX 2: BLEU was previously computed against raw references via
    `ref.split()`, giving tokens like ['A', 'black', 'dog', 'runs', '.'].
    The generated caption is lowercase and punctuation-free, so 'A' never
    matched 'a' and every reference carried a phantom '.' token. That
    deflates every BLEU score for a preprocessing reason, not a modelling
    one. Used by evaluate.py in step 9.
    """
    references = {}
    for filename in filenames:
        references[filename] = [clean_tokenize_text(c) for c in grouped[filename]]

    return references


#------- Save Vocabulary to disk -------
def save_vocabulary(word2idx: dict, path="models/vocab.json"):
    """
    Save word2idx to a JSON file, so the FastAPI service can load the exact
    same vocabulary later without retraining.

    FIX 5: idx2word is deliberately NOT saved. JSON has no integer keys, so
    dumping {5: "dog"} and loading it back gives {"5": "dog"} — and then
    idx2word[predicted_id] raises KeyError inside the decoding loop, because
    predicted_id is an int. Saving only word2idx (whose keys are already
    strings) and rebuilding the inverse on load makes that impossible.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"word2idx": word2idx}, f)
    logger.info(f"Saved Vocabulary ({len(word2idx)} tokens) to {path}")


#------- Load Vocabulary from disk -------
def load_vocabulary(path="models/vocab.json"):
    """
    Load word2idx from JSON and rebuild idx2word with INTEGER keys.
    Both training and the API go through this function, so neither can end
    up with string-keyed indices.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    word2idx = data["word2idx"]
    idx2word = {int(idx): word for word, idx in word2idx.items()}

    logger.info(f"Loaded Vocabulary ({len(word2idx)} tokens) from {path}")
    return word2idx, idx2word
