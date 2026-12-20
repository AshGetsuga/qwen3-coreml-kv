# Understanding Tokenizer
import json
import unicodedata
from pathlib import Path

import regex as re

# Relative to this file, not the current directory, so it works from any working directory
TOKENIZER_PATH = Path(__file__).parent / "weights" / "qwen3-0.6b" / "tokenizer.json"

t = json.load(open(TOKENIZER_PATH))

# Special tokens (<|endoftext|>, <|im_start|>, <|im_end|>, ...) live in added_tokens, NOT in model.vocab
SPECIAL_TOKENS = {tok["content"]: tok["id"] for tok in t["added_tokens"]}
STOP_IDS = {SPECIAL_TOKENS["<|endoftext|>"], SPECIAL_TOKENS["<|im_end|>"]}  # 151643, 151645


def byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode: maps each printable stand-in character back to its byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def pre_processing(s: str, t: dict = t):
    '''
    Normalization + Regex Split
    '''
    # Step 1: Convert to unicode and normalize
    normalized_s = unicodedata.normalize(t['normalizer']['type'], s)

    # Step 2: Regex Split according to defined regex patterns
    regex_pattern = t['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    return re.findall(pattern = regex_pattern, string = normalized_s)


def encode(word: str, vocab: dict = t['model']['vocab'], merges: list[list] = t['model']['merges'], byte_decoder: dict = byte_decoder()):
    '''
    BPE Encoding given string
    '''
    assert len(word) > 0, "Valid string of len atleast 1"
    byte_encoder = {b: c for c, b in byte_decoder.items()}
    
    # Step: Normalize and split text
    processed = pre_processing(s = word) # List of pieces

    # Step: Normalized piece -> UTF-8 Bytes -> Chars -> Merge Chars
    final_token_list = []
    for piece in processed:
        tokens = [byte_encoder[char] for char in piece.encode('utf-8')]
   
        # Step: Create Merges
        for merge in merges: # Iterate through merges

            # Check for valid pairs that can match ranked pair
            i = 0
            new_tokens = []
            # Iterate till all possible substrings are explored
            while i < len(tokens):
                # IF valid pair
                if i < len(tokens) - 1 and [tokens[i], tokens[i + 1]] == merge:
                    new_tokens.append("".join(merge))
                    i += 2
                # Else, add element and move
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens # If pairing completed, update token input

        final_token_list.extend(tokens) # Add BPE result for each piece

    #print(f"Pieces before BPE: {processed}")
    #print(f"Pieces after BPE: {final_token_list}")

    # Step: Encode merges -> tokens
    return [vocab[token] for token in final_token_list]

# Built once at import, not on every decode call: id -> token string (byte stand-ins), plus the specials
ID_TO_TOKEN = {i: s for s, i in t['model']['vocab'].items()}
ID_TO_TOKEN.update({i: s for s, i in SPECIAL_TOKENS.items()})
BYTE_DECODER = byte_decoder()


def decode(tokens: list[int], skip_special: bool = True):
    '''
    Decode Tokens Generated: id -> token string -> stand-in chars -> raw bytes -> UTF-8 text
    '''
    out = bytearray()
    for tok in tokens:
        s = ID_TO_TOKEN[tok]
        if s in SPECIAL_TOKENS:
            # Specials are plain text, not byte stand-ins
            if not skip_special:
                out += s.encode("utf-8")
        else:
            out += bytes(BYTE_DECODER[c] for c in s)
    # Decode all bytes at once: a multi-byte character (emoji) can be split across tokens
    return out.decode("utf-8", errors="replace")

if __name__ == "__main__":

    encode("The cat sat on the tree")