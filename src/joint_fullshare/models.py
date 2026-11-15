"""Full-sharing architecture, identical state_dict keys to the notebook."""
from copy import deepcopy
import torch.nn as nn

class ShareBackboneOCRStrike(nn.Module):

    def __init__(self, ocr_model):
        super().__init__()
        # Ban sao doc lap; giu nguyen keys `ocr.*` cua checkpoint Kaggle.
        self.ocr = deepcopy(ocr_model)
        channels = self.ocr.backbone.proj.out_channels
        self.strike_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, 2),
        )
        self._ocr_frozen = False
        self.freeze_ocr(True)

    def freeze_ocr(self, frozen=True):
        self._ocr_frozen = frozen
        self.ocr.requires_grad_(not frozen)
        self.ocr.train(self.training and (not frozen))
        return self

    def train(self, mode=True):
        super().train(mode)
        # Freeze ca BN running stats va Dropout trong giai doan frozen.
        if self._ocr_frozen:
            self.ocr.eval()
        return self

    def forward(self, img, return_ocr=True):
        feat = self.ocr.backbone(img)
        strike_logits = self.strike_head(feat)
        if not return_ocr:
            return (None, strike_logits)
        batch, channels, height, width = feat.shape
        seq = feat.permute(0, 3, 1, 2).contiguous()
        seq = seq.view(batch, width, channels * height)
        seq = self.ocr.projector(seq)
        # [B, W, C*H] -> [B, W, hidden].
        seq = seq.transpose(0, 1)
        # Neck nhan [W, B, hidden]. Head tra [B, W, vocab_size].
        seq = self.ocr.neck(seq)
        ocr_logits = self.ocr.head(seq)
        return (ocr_logits, strike_logits)
