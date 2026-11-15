from pathlib import Path
import torch
import sys
from copy import deepcopy
import torch.nn as nn

root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "VietNameOCR"))
sys.path.insert(0, str(root_dir/"src"/"share_backbone1"))
from full_sharing import ShareBackboneOCRStrike
from predict import VietNameOCR
from torch.utils.data import DataLoader
from loadStrikeData import StrikeDataset
model_path= root_dir / "models" / "mobilenet_svtr_ctc.pth"
model_config_path = root_dir / "config_mobilenet_svtr_ctc.yml"
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
model= VietNameOCR(
    config_path= model_config_path,
    weights_path= model_path,
    device= device
)
strike_train_dataset = StrikeDataset(
    root=root_dir / "strike" / "train_data",
    annotation_file="train_annotation.txt",
    image_height=model.img_height,
    image_width=model.img_width,
)
strike_loader = DataLoader(
    strike_train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=device.type == "cuda",
)
print("Strike train samples:", len(strike_train_dataset))
base_model= model.model.to(device).eval()
model = ShareBackboneOCRStrike(base_model).to(device)
model.eval()
"""kiem tra xem co lm thay doi trong so?"""
x = torch.randn(4, 3, 32, 256, device=device)
with torch.no_grad():
    original_logits = base_model(x)
    ocr_logits, strike_logits = model(x)
print("OCR:", ocr_logits.shape)
print("Strike:", strike_logits.shape)

max_diff = (original_logits - ocr_logits).abs().max().item()
print("OCR max difference:", max_diff)
torch.testing.assert_close(
    ocr_logits,
    original_logits,
    rtol=1e-5,
    atol=1e-6,
)
model.freeze_ocr(True)
model.train()
criterion= nn.CrossEntropyLoss()
optimizer= torch.optim.AdamW(
    model.strike_head.parameters(),
    lr= 1e-3,
    weight_decay=1e-4,
)
for img, label in strike_loader:
    images=img.to(device)
    labels= label.to(device, dtype= torch.long)
    optimizer.zero_grad()
    _, strike_logits= model(images, return_ocr= False)
    loss= criterion(strike_logits, labels)
    loss.backward()
    optimizer.step()


"""phan evaluate này dùng trên kaggle lười chưa sửa vào đây đâu
   chỉ copy từ đó vào đây thôi có gì sau này cần thì sửa sau
"""
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
strike_eval_dataset= StrikeDataset(
    root="/kaggle/input/datasets/quangvietdz/strike-dataset/strike/train_data",
    annotation_file="/kaggle/input/datasets/quangvietdz/strike-dataset/strike/train_data/test_annotation.txt",
    image_height=32,
    image_width=256,
)
strike_test_loader= DataLoader(
    strike_eval_dataset,
    batch_size= 8,
    shuffle= False,
    num_workers= 4,
    pin_memory= device.type=="cuda"
)
y_true = []
y_pred = []
total_loss = 0.0
total_correct = 0
total_samples = 0
model.eval()

with torch.no_grad():
    pbar = tqdm(strike_test_loader, desc="Evaluating")
    for batch_images, batch_labels in pbar:
        batch_size = batch_images.size(0)
        assert batch_labels.shape == (batch_size,), (
            f"DataLoader trả sai shape: "
            f"images={batch_images.shape}, "
            f"labels={batch_labels.shape}"
        )
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(
            device,
            dtype=torch.long,
        )

        _, strike_logits = model(
            batch_images,
            return_ocr=False,
        )
        batch_predictions = strike_logits.argmax(dim=1)
        loss = criterion(strike_logits, batch_labels)
        total_loss += loss.item() * batch_size
        total_correct += (
            batch_predictions == batch_labels
        ).sum().item()
        total_samples += batch_size

        y_true.extend(batch_labels.cpu().tolist())
        y_pred.extend(batch_predictions.cpu().tolist())

        pbar.set_postfix(
            loss=total_loss / total_samples,
            accuracy=total_correct / total_samples,
        )
avg_loss = total_loss / total_samples
accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=[0, 1],
    average="macro",
    zero_division=0,
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
)

print("\n--- Test results ---")
print(f"Samples       : {total_samples}")
print(f"Correct       : {total_correct}")
print(f"Wrong         : {total_samples - total_correct}")
print(f"Average loss  : {avg_loss:.4f}")
print(f"Accuracy      : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Macro F1      : {macro_f1:.4f}")

print("\n--- Confusion matrix ---")
print("Hàng = nhãn thật, cột = dự đoán")
print("Thứ tự: 0 = Gach_Ten, 1 = Ten")
print(cm)

print("\n--- Classification report ---")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Gach_Ten", "Ten"],
        digits=4,
        zero_division=0,
    )
)
        
    
