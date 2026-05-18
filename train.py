import os
os.environ["TORCH_HOME"] = r"YOUR_PATH\torch_cache"
os.environ["HF_HOME"]    = r"YOUR_PATH\torch_cache"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import Lambda
import timm

TRAIN_DIR = r"YOUR_PATH\dataset\train"
VAL_DIR   = r"YOUR_PATH\dataset\val"

EPOCHS = 50
BATCH  = 32
LR     = 3e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

class SquarePad:
    def __call__(self, image):
        w, h = image.size
        max_dim = max(w, h)
        padding = (int((max_dim - w) / 2), int((max_dim - h) / 2),
                   int((max_dim - w) / 2), int((max_dim - h) / 2))
        return transforms.functional.pad(image, padding, fill=0)

train_tf = transforms.Compose([
    Lambda(SquarePad()),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    Lambda(SquarePad()),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds     = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
val_ds       = datasets.ImageFolder(VAL_DIR,   transform=val_tf)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=True)

print(f"\nClasses: {train_ds.classes}")
print(f"Train: {len(train_ds)} | Val: {len(val_ds)}\n")

model     = timm.create_model("tf_efficientnetv2_s", pretrained=True, num_classes=2)
model     = model.to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
best_acc  = 0.0
scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

def run_epoch(loader, training):
    model.train() if training else model.eval()
    total_loss, correct = 0, 0
    with torch.set_grad_enabled(training):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
                if scaler:
                    with torch.amp.autocast("cuda"):
                        out  = model(imgs)
                        loss = criterion(out, labels)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    out  = model(imgs)
                    loss = criterion(out, labels)
                    loss.backward()
                    optimizer.step()
            else:
                out  = model(imgs)
                loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += (out.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


print("=== Stage 1: warmup head (5 epochs) ===")
for name, p in model.named_parameters():
    if "classifier" not in name:
        p.requires_grad = False

optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

for epoch in range(1, 6):
    tr_loss, tr_acc = run_epoch(train_loader, training=True)
    vl_loss, vl_acc = run_epoch(val_loader,   training=False)
    print(f"  Epoch {epoch}/5 | train acc {tr_acc:.3f} | val acc {vl_acc:.3f}")

print("\n=== Stage 2: full fine-tuning (up to 45 epochs) ===")
for p in model.parameters():
    p.requires_grad = True

optimizer  = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5, verbose=True)
no_improve = 0

for epoch in range(1, 46):
    tr_loss, tr_acc = run_epoch(train_loader, training=True)
    vl_loss, vl_acc = run_epoch(val_loader,   training=False)
    scheduler.step(vl_acc)
    lr_now = optimizer.param_groups[0]['lr']
    print(f"  Epoch {epoch:02d}/45 | train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
          f"val loss {vl_loss:.4f} acc {vl_acc:.3f} | lr {lr_now:.6f}")

    if vl_acc > best_acc:
        best_acc   = vl_acc
        no_improve = 0
        torch.save(model.state_dict(), "toad_model.pth")
        print(f"  ✓ Saved! val acc {best_acc:.3f}")
    else:
        no_improve += 1

    if no_improve >= 15:
        print("\n  Early stopping — no improvement for 15 epochs")
        break

print(f"\nDone! Best accuracy: {best_acc:.1%}")
