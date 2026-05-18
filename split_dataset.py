import os, shutil, random

random.seed(42)
SRC     = r"YOUR_PATH"
CLASSES = {"Frog": "frog", "Toad": "toad"}
SPLIT   = 0.8

for src_name, dst_name in CLASSES.items():
    src_dir = os.path.join(SRC, src_name)
    if not os.path.exists(src_dir):
        print(f"Folder not found: {src_dir}")
        continue
    imgs = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(imgs)
    cut  = int(len(imgs) * SPLIT)
    for phase, files in [("train", imgs[:cut]), ("val", imgs[cut:])]:
        dst = os.path.join(SRC, "dataset", phase, dst_name)
        os.makedirs(dst, exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst, f))
    print(f"{src_name}: {cut} train, {len(imgs)-cut} val")

print("Done!")
