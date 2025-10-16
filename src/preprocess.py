# src/preprocess.py
import os
from PIL import Image
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--src', required=True, help="Path to raw dataset")
parser.add_argument('--dst', required=True, help="Path to save resized dataset")
parser.add_argument('--size', type=int, default=224)
args = parser.parse_args()

os.makedirs(args.dst, exist_ok=True)
classes = [d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src,d))]

for cls in classes:
    src_c = os.path.join(args.src, cls)
    dst_c = os.path.join(args.dst, cls)
    os.makedirs(dst_c, exist_ok=True)
    files = [f for f in os.listdir(src_c) if f.lower().endswith(('jpg','jpeg','png'))]
    for f in tqdm(files, desc=f"Processing {cls}"):
        try:
            img = Image.open(os.path.join(src_c,f)).convert("RGB")
            img = img.resize((args.size,args.size))
            img.save(os.path.join(dst_c,f))
        except Exception as e:
            print("Error with", f, e)
