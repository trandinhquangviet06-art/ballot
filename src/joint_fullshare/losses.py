"""CTC encoding, length validation and greedy decoding from the notebook."""
import torch
import torch.nn as nn
from .data import normalize_text

class OCRCodec:

    def __init__(self, vocab_chars):
        self.blank_id = 0
        self.char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
        self.id_to_char = {index + 1: char for index, char in enumerate(vocab_chars)}
        self.criterion = nn.CTCLoss(blank=0, reduction='mean', zero_infinity=False)

    def calculate_ctc_loss(self, logits, texts):
        batch_size, sequence_length, _ = logits.shape
        if batch_size != len(texts):
            raise ValueError('Số logits OCR không khớp số nhãn.')
        normalized_texts = [normalize_text(text) for text in texts]
        encoded = [[self.char_to_id[char] for char in text] for text in normalized_texts]
        for text, ids in zip(normalized_texts, encoded):
            repeated_neighbors = sum((left == right for left, right in zip(ids, ids[1:])))
            required_steps = len(ids) + repeated_neighbors
            if required_steps > sequence_length:
                raise ValueError(f'Nhãn CTC quá dài: {text!r}. Cần {required_steps} steps, model có {sequence_length}.')
        # Flat targets tren cung device voi logits; length tensors o CPU.
        targets = torch.tensor([token for ids in encoded for token in ids], dtype=torch.long, device=logits.device)
        target_lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.long)
        input_lengths = torch.full((batch_size,), sequence_length, dtype=torch.long)
        log_probs = logits.float().log_softmax(dim=-1)
        log_probs = log_probs.transpose(0, 1).contiguous()
        return self.criterion(log_probs, targets, input_lengths, target_lengths)

    def decode_ocr(self, logits):
        token_sequences = logits.detach().argmax(dim=-1).cpu().tolist()
        decoded = []
        for tokens in token_sequences:
            chars = []
            previous = None
            for token in tokens:
                if token != self.blank_id and token != previous:
                    chars.append(self.id_to_char[token])
                previous = token
            decoded.append(''.join(chars).strip())
        return decoded
