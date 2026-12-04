"""Character-aligned WordPiece encoding for P68."""


def character_pieces(text, tokenizer):
    # Supplying character boundaries prevents WordPiece from merging digits or
    # Latin letters that may carry separate punctuation labels.
    encoded = tokenizer(list(text), is_split_into_words=True, add_special_tokens=False,
                        verbose=False)
    pieces = [[] for _ in text]
    for pos, token in zip(encoded.word_ids(), encoded.input_ids, strict=True):
        pieces[pos].append(token)
    for group in pieces:
        if not group:  # A character removed by tokenizer normalization still needs a label.
            group.append(tokenizer.unk_token_id)
    return pieces
