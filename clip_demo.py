# --- Inspect a few embeddings and a tiny "index" ---
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

IMAGE_DIR = "images"  # your folder
MODEL_ID = "openai/clip-vit-base-patch32"  # CLIP ViT-B/32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # GPU if available

def list_image_files(folder: str):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
    return [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]

# Load CLIP model + processor
model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE).eval()
processor = CLIPProcessor.from_pretrained(MODEL_ID)

# Pick a few images to inspect
files = list_image_files(IMAGE_DIR)[:3]
if not files:
    raise RuntimeError("No images found under 'images'")

emb_list = []
names = []
for p in files:
    img = Image.open(p).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.vision_model(**inputs)
        feat = outputs.pooler_output  # raw tensor, shape (1, 512)
        feat = model.visual_projection(feat)  # project to shared embedding space
        feat = torch.nn.functional.normalize(feat, p=2, dim=1)
    v = feat.cpu().numpy().astype("float32")[0]  # (512,) as NumPy
    emb_list.append(v)
    names.append(p.name)
    print(f"File: {p.name}, embedding shape: {v.shape}, first 8 values: {np.round(v[:8], 5)}")

# Stack into a tiny "index" matrix
index_mat = np.stack(emb_list, axis=0)  # shape (N, 512)
print(f"\nIndex matrix shape: {index_mat.shape}")

# Compute cosine similarity among the sample images (since vectors are normalized)
sim_mat = index_mat @ index_mat.T  # (N, N), values in [-1, 1]
print("\nCosine similarity matrix (rounded):")
print(np.round(sim_mat, 4))
print("\nOrder:", names)