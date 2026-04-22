"""
CLIP + NumPy image similarity search (no FAISS) with saving matched images.

Flow:
1) Index: scan 'images/' -> CLIP embeddings (512-d) -> embeddings.npy + image_paths.npy. [web:41]
2) Query: embed 'images/Avinash.<ext>' -> cosine similarity via NumPy -> top-K file:// URLs -> copy to 'matches/'. [web:47]

Why this avoids your crash:
- No FAISS import or OpenMP-heavy ANN library; similarity uses NumPy dot products on normalized vectors. [web:47]
"""

# -------- Optional: keep threads low to reduce contention on macOS --------
import os  # set before heavy imports if you prefer
os.environ.setdefault("OMP_NUM_THREADS", "1")         # reduce OpenMP threads if any backend uses it [web:47]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # OpenBLAS thread cap [web:47]
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # Apple Accelerate thread cap [web:47]

from pathlib import Path  # paths and file:// URLs [web:47]
import shutil             # for copying matched images [web:47]
import numpy as np        # vector math and similarity [web:47]
from PIL import Image     # image loading and RGB conversion [web:41]
from tqdm import tqdm     # progress bars while embedding [web:47]

import torch              # CLIP runs via PyTorch [web:41]
from transformers import CLIPProcessor, CLIPModel  # CLIP model and preprocessing [web:41]

# Optional: further limit PyTorch threads (won’t introduce extra runtimes)
torch.set_num_threads(1)          # intra-op threads [web:47]
torch.set_num_interop_threads(1)  # inter-op threads [web:47]

# ---------------- Configuration ----------------
IMAGE_DIR = "images"                   # Folder containing all your images (recursive) [web:41]
EMB_PATH = "embeddings.npy"            # Saved embeddings (N, 512) [web:47]
PATHS_NPY = "image_paths.npy"          # Saved list of file paths aligned to embeddings [web:47]
MODEL_ID = "openai/clip-vit-base-patch32"  # CLIP ViT-B/32 image encoder (512-d output) [web:41]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Prefer GPU if available [web:41]
BATCH_SIZE = 32                        # Batch size for embedding [web:41]
TOP_K = 20                             # How many results to return [web:47]
MATCHES_DIR = "matches"                # Destination folder where matches are copied [web:47]

# ---------------- Utilities ----------------
def path_to_file_url(p: Path) -> str:
    """
    Convert a local path to a file:// URL using Path.as_uri() (RFC-compliant and cross-platform). [web:47]
    """
    return p.resolve().as_uri()

def list_image_files(folder: str) -> list[Path]:
    """
    Recursively collect common image files from 'folder'. [web:41]
    """
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
    return [p for p in Path(folder).rglob("*") if p.suffix.lower() in exts]

# ---------------- CLIP loading ----------------
def load_clip(model_id: str = MODEL_ID, device: str = DEVICE):
    """
    Load CLIP model and processor from Hugging Face; the processor handles resizing/normalization. [web:41]
    """
    model = CLIPModel.from_pretrained(model_id).to(device).eval()  # image encoder ready for inference [web:41]
    processor = CLIPProcessor.from_pretrained(model_id)            # preprocessing for CLIP inputs [web:41]
    return model, processor

# ---------------- Embedding helpers ----------------
def load_images(paths: list[str]):
    """
    Load images safely and convert to RGB; skip unreadable files. Returns (images, kept_indices). [web:41]
    """
    imgs, keep = [], []
    for i, p in enumerate(paths):
        try:
            imgs.append(Image.open(p).convert("RGB"))  # normalize color mode [web:41]
            keep.append(i)  # record index kept [web:41]
        except Exception:
            pass  # skip corrupt or unreadable files [web:41]
    return imgs, keep

def embed_images(paths: list[str], model: CLIPModel, processor: CLIPProcessor, device: str) -> np.ndarray:
    """
    Embed a list of image paths into L2-normalized CLIP vectors (N, 512). [web:41]
    """
    all_embs = []
    for i in tqdm(range(0, len(paths), BATCH_SIZE), desc="Embedding images"):
        batch_paths = paths[i:i+BATCH_SIZE]  # take a batch of file paths [web:41]
        images, keep = load_images(batch_paths)  # load valid PIL images [web:41]
        if not images:
            continue  # skip if none loaded [web:41]
        inputs = processor(images=images, return_tensors="pt").to(device)  # preprocess to tensors [web:41]
        with torch.no_grad():  # inference mode
            feats = model.get_image_features(**inputs)  # (B, 512) embeddings for ViT-B/32 [web:41]
        feats = torch.nn.functional.normalize(feats, p=2, dim=1)  # L2-normalize rows for cosine computation [web:47]
        all_embs.append(feats.cpu().numpy().astype("float32"))  # move to CPU and collect [web:47]
    if not all_embs:
        return np.zeros((0, 512), dtype="float32")  # handle no data edge case [web:47]
    return np.concatenate(all_embs, axis=0)  # stack batches to (N, 512) [web:47]

def embed_single_image(path: str, model: CLIPModel, processor: CLIPProcessor, device: str) -> np.ndarray:
    """
    Embed a single image into a L2-normalized (1, 512) vector. [web:41]
    """
    img = Image.open(path).convert("RGB")  # load and normalize to RGB [web:41]
    inputs = processor(images=img, return_tensors="pt").to(device)  # preprocess [web:41]
    with torch.no_grad():
        feat = model.get_image_features(**inputs)  # (1, 512) [web:41]
    feat = torch.nn.functional.normalize(feat, p=2, dim=1)  # normalize [web:47]
    return feat.cpu().numpy().astype("float32")  # return as NumPy [web:47]

# ---------------- Indexing ----------------
def build_index(image_dir: str = IMAGE_DIR, emb_path: str = EMB_PATH, paths_npy: str = PATHS_NPY):
    """
    Build embeddings for all images and save both embeddings and aligned path list. [web:47]
    """
    files = list_image_files(image_dir)  # discover images recursively [web:41]
    if not files:
        raise RuntimeError(f"No images found under {image_dir}")  # guard [web:47]
    paths = [str(p) for p in files]  # store as strings for serialization [web:47]

    model, processor = load_clip()  # load CLIP for bulk embedding [web:41]
    embs = embed_images(paths, model, processor, DEVICE)  # (N, 512) [web:41]
    if embs.shape[0] == 0:
        raise RuntimeError("No embeddings produced; check images and formats")  # guard [web:47]

    # Ensure normalized (safety)
    embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)  # cosine-ready [web:47]

    np.save(emb_path, embs)              # save embeddings array [web:47]
    np.save(paths_npy, np.array(paths))  # save aligned path list [web:47]
    print(f"Saved {embs.shape[0]} embeddings to {emb_path}")  # info [web:47]

# ---------------- Search and save ----------------
def search_similar(query_image: str, k: int = TOP_K, emb_path: str = EMB_PATH, paths_npy: str = PATHS_NPY):
    """
    Compute cosine similarity between query embedding and all stored embeddings; return URLs, scores, and source Paths. [web:47]
    """
    if not os.path.exists(emb_path) or not os.path.exists(paths_npy):
        raise RuntimeError("Embeddings not found; run build_index(image_dir) first")  # guard [web:47]
    embs = np.load(emb_path)  # (N, 512) normalized embeddings [web:47]
    paths = np.load(paths_npy, allow_pickle=True).tolist()  # aligned file paths [web:47]

    model, processor = load_clip()  # load CLIP for the query [web:41]
    q = embed_single_image(query_image, model, processor, DEVICE)  # (1, 512) [web:41]
    q /= (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)  # normalize [web:47]

    # Cosine similarity via dot product with normalized vectors
    sims = embs @ q[0]  # shape: (N,) [web:47]
    k = min(k, len(sims))  # guard for small N [web:47]
    top_idx = np.argpartition(-sims, kth=k-1)[:k]  # partial top-k [web:47]
    top_idx = top_idx[np.argsort(-sims[top_idx])]  # sort top-k by score descending [web:47]

    urls = [path_to_file_url(Path(paths[i])) for i in top_idx]  # file:// URLs [web:47]
    scores = sims[top_idx].round(6).tolist()  # similarity scores [web:47]
    top_paths = [Path(paths[i]) for i in top_idx]  # original file Paths [web:47]
    return urls, scores, top_paths  # return three values for downstream saving [web:47]

def save_matches(src_paths: list[Path], dest_dir: str = MATCHES_DIR) -> list[Path]:
    """
    Copy matched files into dest_dir (created if missing) and return destination Paths. [web:47]
    """
    d = Path(dest_dir)
    d.mkdir(parents=True, exist_ok=True)  # ensure destination exists [web:47]
    out_paths = []
    for p in src_paths:
        dst = d / p.name
        # Avoid overwriting different files with the same name by appending a numeric suffix
        if dst.exists() and not dst.samefile(p):
            stem, ext = dst.stem, dst.suffix
            i = 1
            while True:
                candidate = d / f"{stem}_{i}{ext}"
                if not candidate.exists():
                    dst = candidate
                    break
                i += 1
        shutil.copy2(p, dst)  # preserve metadata [web:47]
        out_paths.append(dst)
    return out_paths  # destination copies [web:47]

# ---------------- Example usage ----------------
if __name__ == "__main__":
    # 1) Build index once (or after adding/removing images):
    # build_index(IMAGE_DIR)  # writes embeddings.npy + image_paths.npy [web:47]

    # 2) Query your "Avinash" image (set correct extension), get URLs/scores/paths, and copy matches:
    query_img = "images/Avinash.jpeg"  # or .png/.jpeg [web:41]
    urls, scores, top_paths = search_similar(query_img, k=TOP_K)
    saved = save_matches(top_paths, dest_dir=MATCHES_DIR)
    print("URLs:", urls)
    print("Scores:", scores)
    print("Saved copies:", [str(p) for p in saved])
    pass
