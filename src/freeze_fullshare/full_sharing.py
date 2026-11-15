from pathlib import Path
import torch
import sys
from copy import deepcopy
import torch.nn as nn
root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "VietNameOCR"))
from predict import VietNameOCR
model_path= root_dir / "models" / "mobilenet_svtr_ctc.pth"
model_config_path = root_dir / "config_mobilenet_svtr_ctc.yml"
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
model= VietNameOCR(
    config_path= model_config_path,
    weights_path= model_path,
    device= device
)
class ShareBackboneOCRStrike(nn.Module):
    def __init__(self, ocr_model):
        super().__init__()
        """copy trong so mo hinh"""
        self.ocr= deepcopy(ocr_model)
        channels= self.ocr.backbone.proj.out_channels
        self.strike_head= nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels,2)
        )
        self._ocr_frozen = False
        self.freeze_ocr(True)
    def freeze_ocr(self, frozen=True):
        self._ocr_frozen= frozen
        self.ocr.requires_grad_(not frozen)
        self.ocr.train(self.training and not frozen)
        return self
    def train(self, mode = True):
        super().train(mode)
        # model.train() không được bật lại train mode cho OCR
        # trong giai đoạn chỉ train strike_head.
        if self._ocr_frozen:
            self.ocr.eval()
        return self
    def forward(self, img, return_ocr=True):
        feat = self.ocr.backbone(img)  # Backbone chỉ chạy một lần cho cả hai nhánh
        strike_logits = self.strike_head(feat)
        if not return_ocr:
            return None, strike_logits
        batch, channels, height, width = feat.shape
        seq = feat.permute(0, 3, 1, 2).contiguous()
        seq = seq.view(batch, width, channels * height) 
        seq= self.ocr.projector(seq)
        """Linear(512, 256) nen feat xuong 256"""
        seq= seq.transpose(0,1)
        """doi cho B vaf W vi svtr yeu cau W o dau"""
        seq=self.ocr.neck(seq)
        """svtr se doi lai B len dau"""
        ocr_logits = self.ocr.head(seq)
        # [B, 64, vocab_size]
        return ocr_logits, strike_logits
    




