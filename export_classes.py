# export_classes.py
import os, pathlib
DATA_DIR = r"data/plant_resized"  # adjust if needed
classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
pathlib.Path("class_names.txt").write_text("\n".join(classes), encoding="utf-8")
print("Wrote class_names.txt with", len(classes), "classes")
