# 🖼️ CLIP Image Similarity Search

> Semantic image search and similarity detection using OpenAI CLIP — powered by pure NumPy, no FAISS required.

A two-script toolkit that generates 512-dimensional image embeddings using OpenAI's [CLIP](https://openai.com/research/clip) (`ViT-B/32`) model, persists them to disk, and retrieves the most visually similar images to any query — with matched files automatically copied to an output folder.

---

## 📦 Scripts at a Glance

| Script | Purpose |
|--------|---------|
| `clip_search.py` | **Production** — full index + search + save pipeline |
| `clip_demo.py` | **Diagnostic** — inspect embeddings and similarity on 3 sample images |

---

## 🚀 Features

- 📂 Recursively scans a folder and indexes all images
- 🧠 Generates 512-dimensional CLIP embeddings (`ViT-B/32`)
- 💾 Persists embeddings to disk (`embeddings.npy` + `image_paths.npy`) — index once, query anytime
- 🔍 Cosine similarity via NumPy dot products — no FAISS, no OpenMP crashes
- 📋 Returns ranked results as `file://` URLs with similarity scores
- 📁 Automatically copies matched images into a `matches/` folder
- ⚡ GPU acceleration (`cuda`) with automatic CPU fallback
- 🔢 Batch embedding with `tqdm` progress bars
- 🧵 Thread-safe: caps OpenMP / OpenBLAS / Apple Accelerate threads to prevent macOS crashes
- 🔬 Diagnostic mode to inspect raw embeddings and print full similarity matrix

---

## 📁 Project Structure

```
project/
├── images/                  # Input images (recursive scan)
│   ├── photo1.jpg
│   ├── photo2.png
│   └── subdir/
│       └── photo3.jpeg
│
├── matches/                 # Top-K query results copied here
│
├── embeddings.npy           # Saved index: (N, 512) float32 embeddings
├── image_paths.npy          # Saved index: aligned list of N file paths
│
├── clip_search.py           # Production: index + search + save
├── clip_demo.py             # Diagnostic: embed 3 images, print similarity matrix
└── README.md
```

---

## 🛠️ Installation

**Prerequisites:** Python 3.8+

```bash
pip install torch transformers pillow numpy tqdm
```

> 💡 For GPU support, install the CUDA-compatible PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## ▶️ Usage

### `clip_search.py` — Production Search

#### Step 1: Build the Index *(run once)*

Scans `images/`, embeds every image in batches, and saves the index to disk:

```python
# Uncomment in clip_search.py __main__ block:
build_index(IMAGE_DIR)    # writes embeddings.npy + image_paths.npy
```

Or import and call directly:

```python
from clip_search import build_index
build_index("images")
```

> ✅ Re-run only when images are added or removed from the folder.

#### Step 2: Query for Similar Images

```python
from clip_search import search_similar, save_matches

urls, scores, top_paths = search_similar("images/Avinash.jpeg", k=20)
saved = save_matches(top_paths, dest_dir="matches")

print("URLs:",   urls)
print("Scores:", scores)
print("Saved:",  [str(p) for p in saved])
```

Or run via terminal (set `query_img` at the bottom of `clip_search.py`):

```bash
python clip_search.py
```

---

### `clip_demo.py` — Diagnostic Inspection

Embeds the first 3 images found in `images/` and prints their embeddings and a full cosine similarity matrix. Use this to verify the model is working before running the full pipeline.

```bash
python clip_demo.py
```

---

## 🧠 How It Works

### Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    CLIP ViT-B/32                        │
│                                                         │
│  Image  →  vision_model()  →  pooler_output  →         │
│            visual_projection()  →  L2 normalize         │
│                          ↓                              │
│               512-dim embedding vector                  │
└─────────────────────────────────────────────────────────┘
```

Each image is converted to a 512-dimensional vector that captures its **semantic visual meaning**. Two images of cats will be close in this vector space even if the photos look very different.

---

### Phase 1 — Indexing (`build_index`)

```
images/ folder
     │
     ▼
list_image_files()       ← recursive scan (.jpg/.png/.webp/.bmp/.tif etc.)
     │
     ▼
embed_images()           ← batched CLIP encoding (BATCH_SIZE = 32)
     │                      skips unreadable/corrupt files
     ▼
L2 normalize             ← unit-scale so dot product ≡ cosine similarity
     │
     ▼
embeddings.npy           ← (N, 512) float32 matrix saved to disk
image_paths.npy          ← aligned list of N absolute file paths
```

---

### Phase 2 — Querying (`search_similar`)

```
query image path
     │
     ▼
embed_single_image()     ← same CLIP pipeline, single image
     │
     ▼
load embeddings.npy      ← (N, 512) index loaded from disk
     │
     ▼
sims = embs @ query[0]   ← (N,) cosine similarity scores
     │
     ▼
np.argpartition(-sims)   ← efficient top-K selection
     │
     ▼
sort top-K by score      ← descending order
     │
     ▼
file:// URLs + scores    ← returned to caller
     │
     ▼
save_matches()           ← copies matched files into matches/
                            handles filename conflicts with numeric suffix
```

---

### CLIP Embedding Pipeline Detail

| Stage | What Happens | Output Shape |
|-------|-------------|-------------|
| `processor()` | Resize, normalize pixels → tensor | `(B, 3, 224, 224)` |
| `vision_model()` | ViT encoder splits image into patches | `(B, 197, 768)` |
| `pooler_output` | `[CLS]` token — summarizes whole image | `(B, 768)` |
| `visual_projection` | Linear map → shared CLIP space | `(B, 512)` |
| `normalize` | L2 unit-scale | `(B, 512)` |

> The `[CLS]` token acts as a global summary of the image — a single vector that encodes overall visual content, style, and semantics.

---

### Cosine Similarity

Since all vectors are L2-normalized:

```
cosine_similarity(A, B)  =  A · B  =  dot product
```

The full similarity matrix (used in `clip_demo.py`) is computed as:

```python
sim_mat = index_mat @ index_mat.T    # shape: (N, N)
```

| Score | Meaning |
|-------|---------|
| `1.0` | Identical images |
| `0.8 – 0.99` | Highly similar (same subject / scene) |
| `0.5 – 0.79` | Moderately similar |
| `< 0.5` | Largely unrelated |

---

## 📊 Example Output

### `clip_search.py`

```
Embedding images: 100%|████████████| 8/8 [00:22<00:00,  2.8s/it]
Saved 256 embeddings to embeddings.npy

URLs:
  file:///project/images/Avinash.jpeg
  file:///project/images/portrait_01.jpg
  file:///project/images/headshot_2024.png
  ...

Scores: [1.0, 0.9412, 0.9187, 0.8834, ...]

Saved copies:
  matches/Avinash.jpeg
  matches/portrait_01.jpg
  matches/headshot_2024.png
  ...
```

### `clip_demo.py`

```
File: cat.jpg  | embedding shape: (512,) | first 8: [ 0.02145  -0.01832  0.04471 ...]
File: dog.jpg  | embedding shape: (512,) | first 8: [ 0.01923  -0.02011  0.03894 ...]
File: car.jpg  | embedding shape: (512,) | first 8: [-0.00341   0.03512 -0.01204 ...]

Index matrix shape: (3, 512)

Cosine similarity matrix (rounded):
[[1.0000 0.8123 0.4211]
 [0.8123 1.0000 0.3987]
 [0.4211 0.3987 1.0000]]

Order: ['cat.jpg', 'dog.jpg', 'car.jpg']
```

---

## ⚙️ Configuration

All settings live at the top of `clip_search.py`:

```python
IMAGE_DIR   = "images"                        # Folder to scan for input images
EMB_PATH    = "embeddings.npy"                # Path to save/load the embedding matrix
PATHS_NPY   = "image_paths.npy"              # Path to save/load aligned file paths
MODEL_ID    = "openai/clip-vit-base-patch32"  # CLIP model variant from Hugging Face
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE  = 32                              # Images processed per embedding batch
TOP_K       = 20                              # Number of similar results to return
MATCHES_DIR = "matches"                       # Destination folder for matched image copies
```

---

### 🧵 Thread Limiting (macOS Crash Prevention)

These are set **before all imports** to prevent OpenMP / multi-runtime crashes on macOS:

```python
os.environ.setdefault("OMP_NUM_THREADS", "1")         # OpenMP thread cap
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # OpenBLAS thread cap
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # Apple Accelerate cap

torch.set_num_threads(1)           # PyTorch intra-op threads
torch.set_num_interop_threads(1)   # PyTorch inter-op threads
```

> On Linux or Windows, you can safely remove these or increase the limits for faster multi-threaded embedding.

---

### 🔁 Filename Conflict Handling

If two matched images have the same filename, `save_matches()` appends a numeric suffix instead of overwriting:

```
matches/photo.jpg       ← first file
matches/photo_1.jpg     ← second file with same name
matches/photo_2.jpg     ← third, and so on
```

---

## 📌 Use Cases

| Use Case | Description |
|----------|-------------|
| 🔎 Image similarity search | Find top-K most visually/semantically similar images |
| 🖼️ Duplicate detection | Identify near-identical images across large datasets |
| 👤 Face / person search | Find all photos of a specific person in a collection |
| 🧠 Semantic retrieval | Retrieve images by meaning, not filename or metadata |
| 🤖 Recommendation systems | Power visual recommendation or "more like this" features |
| 📦 Vector DB seeding | Pre-compute embeddings for FAISS / Pinecone / Weaviate |
| 🔬 Model diagnostics | Verify CLIP embeddings are correct before production use |

---

## 🔮 Roadmap

- [ ] Text-to-image search using CLIP text encoder
- [ ] FAISS / Pinecone / Weaviate integration for large-scale indexing
- [ ] REST API with FastAPI
- [ ] Streamlit UI for interactive image search
- [ ] Incremental index updates (add/remove images without full rebuild)
- [ ] Support for additional CLIP variants (`ViT-L/14`, `ViT-H/14`)
- [ ] Thumbnail preview grid in search results
- [ ] Export results to JSON / CSV

---

## 📚 Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| [PyTorch](https://pytorch.org/) | ≥ 1.12 | Tensor ops & GPU acceleration |
| [Hugging Face Transformers](https://huggingface.co/docs/transformers) | ≥ 4.20 | CLIP model & processor |
| [Pillow](https://python-pillow.org/) | ≥ 9.0 | Image loading & RGB normalization |
| [NumPy](https://numpy.org/) | ≥ 1.21 | Embedding storage & cosine similarity |
| [tqdm](https://tqdm.github.io/) | ≥ 4.60 | Progress bars during batch embedding |

---

## ❓ FAQ

**Q: Do I need a GPU?**
No. The scripts run on CPU automatically. GPU (`cuda`) is used if available and will be significantly faster for large image sets.

**Q: How large can my image set be?**
Comfortably up to tens of thousands of images with pure NumPy. Beyond ~100K images, consider FAISS or a vector database for faster search.

**Q: What image formats are supported?**
`.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`, `.tif`, `.tiff`

**Q: What does `clip_demo.py` add over `clip_search.py`?**
`clip_demo.py` exposes the raw internal CLIP pipeline (`vision_model → pooler_output → visual_projection`) step-by-step and is intended for debugging and understanding embeddings — not production use.

**Q: Why not use FAISS?**
FAISS pulls in OpenMP-heavy native libraries that can crash on macOS (especially Apple Silicon). For datasets under ~100K images, NumPy dot products are fast enough and crash-free.

---

## 📄 License

This project uses the pretrained [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) model from Hugging Face, subject to [OpenAI's CLIP license](https://github.com/openai/CLIP/blob/main/LICENSE). Refer to the respective licenses before production or commercial use.

---

## 🤝 Contributing

Pull requests are welcome. For significant changes, please open an issue first to discuss what you'd like to change or add.

---

*Built with 🤗 Hugging Face Transformers and OpenAI CLIP*
