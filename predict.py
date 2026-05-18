import os, sys
os.environ["TORCH_HOME"] = r"YOUR_PATH\torch_cache"

import torch
from torchvision import transforms
from torchvision.transforms import Lambda
from PIL import Image
import timm

CLASSES    = ["frog", "toad"]
MODEL_PATH = r"YOUR_PATH\toad_model.pth"
EXTS       = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SquarePad:
    def __call__(self, image):
        w, h = image.size
        max_dim = max(w, h)
        padding = (int((max_dim - w) / 2), int((max_dim - h) / 2),
                   int((max_dim - w) / 2), int((max_dim - h) / 2))
        return transforms.functional.pad(image, padding, fill=0)

tf = transforms.Compose([
    Lambda(SquarePad()),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = timm.create_model("tf_efficientnetv2_s", pretrained=False, num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

def get_probs(path):
    img    = Image.open(path).convert("RGB")
    tensor = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    return probs

def predict_folder(folder, target_class):
    files = sorted([
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(EXTS)
    ])
    if not files:
        print(f"No images found in: {folder}")
        return

    emoji_map = {"frog": "🐸", "toad": "🦎"}

    print(f"\nFolder: {folder}")
    print(f"Files found: {len(files)}")
    print(f"Looking for: {emoji_map[target_class]} {target_class.upper()}\n")
    print(f"  {'Class':<12} {'Conf.':<8} {'Progress':<22} File")
    print("  " + "─" * 70)

    results   = {"frog": 0, "toad": 0}
    uncertain = []

    for path in files:
        try:
            probs    = get_probs(path)
            target_p = probs[CLASSES.index(target_class)].item()
            winner   = CLASSES[probs.argmax()]
            conf     = probs.max().item()
            bar      = "█" * int(conf * 20)
            print(f"  {emoji_map[winner]} {winner.upper():<5}  {conf:.1%}  {bar:<20}  {os.path.basename(path)}")
            results[winner] += 1
            if target_p <= 0.50:
                uncertain.append((path, target_p))
        except Exception as e:
            print(f"  ⚠️  Error: {os.path.basename(path)} — {e}")

    total = sum(results.values())
    print("  " + "─" * 70)
    print(f"\n  📊 Total: {total} photos")
    print(f"  🐸 frog: {results['frog']} ({results['frog']/total:.1%})")
    print(f"  🦎 toad: {results['toad']} ({results['toad']/total:.1%})")

    if uncertain:
        uncertain.sort(key=lambda x: x[1])
        label = "Frogs" if target_class == "frog" else "Toads"
        print(f"\n  ⚠️  {label} with confidence ≤ 50% ({len(uncertain)} total):")
        print("  " + "─" * 50)
        for p, prob in uncertain:
            print(f"    {emoji_map[target_class]}? {prob:.1%}  {p}")
        print(f"\n  Open all in Explorer? (y/n): ", end="")
        if input().strip().lower() == "y":
            import subprocess
            for p, _ in uncertain:
                subprocess.Popen(f'explorer /select,"{p}"')
            print(f"  Opened {len(uncertain)} files.")
    else:
        label = "frogs" if target_class == "frog" else "toads"
        print(f"\n  ✅ No uncertain {label} found!")

def predict_one_verbose(path):
    probs = get_probs(path)
    print(f"\nPhoto: {path}")
    for cls, prob in zip(CLASSES, probs):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<6} {prob:.1%}  {bar}")
    winner = CLASSES[probs.argmax()]
    print(f"\n  Result: {'🐸' if winner == 'frog' else '🦎'} {winner.upper()}")


if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
    predict_one_verbose(sys.argv[1])
else:
    print("\n  🐸🦎 FrogToad Classifier")
    print("  " + "─" * 30)
    print("  What do you want to check?")
    print("  1 — Frogs 🐸 (dataset\\train\\frog)")
    print("  2 — Toads 🦎 (dataset\\train\\toad)")
    print()
    choice = input("  Choice (1/2): ").strip()

    if choice == "1":
        folder, target_class = r"YOUR_PATH\dataset\train\frog", "frog"
    elif choice == "2":
        folder, target_class = r"YOUR_PATH\dataset\train\toad", "toad"
    else:
        print("  Invalid choice. Enter 1 or 2.")
        sys.exit(1)

    predict_folder(folder, target_class)
