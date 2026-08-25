import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from src.utils import logger
from src.preprocessing import tokenize_references


#------- Generate a caption for one image -------
def generate_caption(image_features, decoder, word2idx, idx2word, max_len, device):
    """
    Autoregressively generate a caption: start with <start>, repeatedly
    predict the next word and feed it back in, until <end> is produced
    or max_len is reached. No teacher forcing here — at inference time
    there is no ground-truth previous word to feed in.
    """
    decoder.eval()

    image_features = image_features.unsqueeze(0).to(device)

    h0 = decoder.feature_projection(image_features).unsqueeze(0)
    c0 = torch.zeros_like(h0)

    current_word = torch.tensor([[word2idx["<start>"]]]).to(device)
    generated_ids = []

    with torch.no_grad():
        for _ in range(max_len):
            embedded = decoder.embedding(current_word)
            lstm_out, (h0, c0) = decoder.lstm(embedded, (h0, c0))
            outputs = decoder.fc_out(lstm_out.squeeze(1))

            predicted_id = outputs.argmax(dim=1).item()

            if predicted_id == word2idx["<end>"]:
                break

            generated_ids.append(predicted_id)
            current_word = torch.tensor([[predicted_id]]).to(device)

    caption_words = [idx2word[idx] for idx in generated_ids]
    return " ".join(caption_words)


#------- Evaluate BLEU-1 through BLEU-4 over a set of images -------
def evaluate_bleu(filenames, features_dict, grouped, decoder, word2idx, idx2word, max_len, device):
    """
    Generate a caption for every image in `filenames`, compare against
    its reference captions, and compute average BLEU-1 through BLEU-4
    across the whole set.

    References are tokenized with tokenize_references() — the SAME
    clean_tokenize_text() used to build the vocabulary and encode
    generated captions. Comparing raw (uppercase, punctuated) references
    against lowercase punctuation-free generated captions would silently
    deflate every score for a preprocessing reason, not a modelling one.
    """
    smoothie = SmoothingFunction().method1
    references_dict = tokenize_references(filenames, grouped)

    bleu1_scores, bleu2_scores, bleu3_scores, bleu4_scores = [], [], [], []
    generated_captions = {}

    for filename in filenames:
        image_feat = features_dict[filename]
        generated = generate_caption(image_feat, decoder, word2idx, idx2word, max_len, device)
        generated_captions[filename] = generated

        references = references_dict[filename]
        candidate = generated.split()

        bleu1_scores.append(sentence_bleu(references, candidate, weights=(1, 0, 0, 0), smoothing_function=smoothie))
        bleu2_scores.append(sentence_bleu(references, candidate, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie))
        bleu3_scores.append(sentence_bleu(references, candidate, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie))
        bleu4_scores.append(sentence_bleu(references, candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie))

    results = {
        "BLEU-1": sum(bleu1_scores) / len(bleu1_scores),
        "BLEU-2": sum(bleu2_scores) / len(bleu2_scores),
        "BLEU-3": sum(bleu3_scores) / len(bleu3_scores),
        "BLEU-4": sum(bleu4_scores) / len(bleu4_scores),
    }

    logger.info(f"Evaluated {len(filenames)} images — {results}")

    return results, generated_captions


#------- Generate a caption for one image using beam search -------
def beam_search_caption(image_features, decoder, word2idx, idx2word, max_len, device, beam_width=3):
    """
    Beam search decoding: keep the top beam_width partial sequences alive
    at every step, scored by cumulative log-probability, instead of
    greedily taking the single best next word each time.
    """
    decoder.eval()

    image_features = image_features.unsqueeze(0).to(device)
    h0 = decoder.feature_projection(image_features).unsqueeze(0)
    c0 = torch.zeros_like(h0)

    start_token = word2idx["<start>"]
    beams = [([start_token], 0.0, h0, c0)]
    completed = []

    with torch.no_grad():
        for _ in range(max_len):
            candidates = []
            for token_ids, log_prob, h, c in beams:
                if token_ids[-1] == word2idx["<end>"]:
                    completed.append((token_ids, log_prob))
                    continue

                current_word = torch.tensor([[token_ids[-1]]]).to(device)
                embedded = decoder.embedding(current_word)
                lstm_out, (h_new, c_new) = decoder.lstm(embedded, (h, c))
                logits = decoder.fc_out(lstm_out.squeeze(1))
                log_probs = torch.log_softmax(logits, dim=1).squeeze(0)

                top_log_probs, top_ids = log_probs.topk(beam_width)
                for lp, idx in zip(top_log_probs.tolist(), top_ids.tolist()):
                    candidates.append((token_ids + [idx], log_prob + lp, h_new, c_new))

            if not candidates:
                break

            candidates.sort(key=lambda x: x[1], reverse=True)
            beams = candidates[:beam_width]

            if all(b[0][-1] == word2idx["<end>"] for b in beams):
                completed.extend([(b[0], b[1]) for b in beams])
                break

        completed.extend([(t, lp) for t, lp, _, _ in beams if (t, lp) not in completed])

    best_tokens, _ = max(completed, key=lambda x: x[1] / len(x[0]))
    generated_ids = [tid for tid in best_tokens if tid not in (word2idx["<start>"], word2idx["<end>"])]
    caption_words = [idx2word[idx] for idx in generated_ids]
    return " ".join(caption_words)


#------- Compare greedy vs beam search, and collect sample captions -------
def compare_decoding_strategies(filenames, features_dict, grouped, decoder, word2idx, idx2word, max_len, device, beam_width=3):
    """
    For each filename, generate a caption with BOTH greedy and beam search,
    and compute per-image BLEU-4 for each — gives sample captions and a
    greedy-vs-beam comparison from one pass.
    """
    smoothie = SmoothingFunction().method1
    references_dict = tokenize_references(filenames, grouped)

    rows = []
    for filename in filenames:
        image_feat = features_dict[filename]
        greedy_caption = generate_caption(image_feat, decoder, word2idx, idx2word, max_len, device)
        beam_caption = beam_search_caption(image_feat, decoder, word2idx, idx2word, max_len, device, beam_width)

        references = references_dict[filename]
        greedy_bleu4 = sentence_bleu(references, greedy_caption.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        beam_bleu4 = sentence_bleu(references, beam_caption.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)

        rows.append({
            "filename": filename,
            "references": grouped[filename],
            "greedy_caption": greedy_caption,
            "beam_caption": beam_caption,
            "greedy_bleu4": greedy_bleu4,
            "beam_bleu4": beam_bleu4,
        })

    rows.sort(key=lambda r: r["greedy_bleu4"], reverse=True)
    return rows