import os

BASE    = r"YOUR_PATH\dataset"
FOLDERS = ["frog", "toad", r"train\frog", r"train\toad", r"val\frog", r"val\toad"]

for folder in FOLDERS:
    path = os.path.join(BASE, folder)
    if not os.path.exists(path):
        print(f"Skipping (not found): {path}")
        continue
    files = sorted([f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    for i, filename in enumerate(files, start=1):
        ext = os.path.splitext(filename)[1].lower()
        os.rename(os.path.join(path, filename), os.path.join(path, f"{i}{ext}"))
    print(f"{folder}: {len(files)} files renamed")

print("Done!")
