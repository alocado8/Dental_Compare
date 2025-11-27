# 🚀 Quick Start Guide - AI Oral Twin

Get your dental monitoring system running in 5 minutes!

## ⚡ Installation (2 minutes)

```bash
# 1. Navigate to project
cd Dental_Compare

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python test_system.py
```

**Expected output**: All tests should pass ✅

## 🎯 Usage Workflow

### Option A: Full Pipeline (Recommended for first use)

```bash
python main.py \
  --mode full \
  --mesh path/to/tooth.obj \
  --target_image path/to/photo.jpg \
  --output_dir ./results
```

**What it does**:
1. Converts your mesh to Neural SDF (saves to `results/models/tooth_t0.pth`)
2. Optimizes pose to match the photo
3. Saves transformation matrix to `results/transformation_matrix.npy`
4. Creates visualization in `results/visualization.png`

**Time**: ~10-15 minutes on GPU, ~30-60 minutes on CPU

---

### Option B: Two-Phase Workflow (Recommended for production)

**Phase 1: Baking** (Do once per patient)
```bash
python main.py \
  --mode bake \
  --mesh tooth.obj \
  --output_dir ./trained_models
```

**Phase 2: Tracking** (Run on every new photo)
```bash
python main.py \
  --mode track \
  --model trained_models/tooth_t0.pth \
  --target_image new_photo.jpg \
  --output_dir ./results
```

**Time**:
- Baking: 8-15 min (once)
- Tracking: 2-3 min (per photo)

---

## 📊 Understanding Results

After running, check these files:

```
results/
├── transformation_matrix.npy   # 4x4 pose matrix (USE THIS!)
├── residual_map.png           # Error heatmap (lower = better)
├── visualization.png          # Side-by-side comparison
└── results.json               # Complete statistics
```

### Loading Results in Python

```python
import numpy as np
import json

# Load transformation matrix
T = np.load('results/transformation_matrix.npy')
print("Translation:", T[:3, 3])  # 3D position
print("Rotation:", T[:3, :3])    # 3x3 rotation matrix

# Load statistics
with open('results/results.json', 'r') as f:
    stats = json.load(f)
print("Mean residual error:", stats['tracking']['residual_mean'])
```

---

## 🎚️ Tuning Parameters

### High-Quality Baking
```bash
python main.py --mode bake \
  --mesh tooth.obj \
  --num_samples 500000 \
  --num_epochs 1000 \
  --batch_size 32768
```

### Fast Tracking
```bash
python main.py --mode track \
  --model tooth_t0.pth \
  --target_image photo.jpg \
  --num_iterations 100 \
  --learning_rate 0.02
```

### Better Initial Guess
```bash
python main.py --mode track \
  --model tooth_t0.pth \
  --target_image photo.jpg \
  --init_tx 0.5 --init_ty -0.2 --init_tz 0.3
```

---

## 🔧 Troubleshooting

### GPU Out of Memory
```bash
# Reduce batch size
python main.py --mode bake --batch_size 8192

# Or use CPU (slower)
python main.py --mode bake --device cpu
```

### Poor Convergence
```bash
# More iterations
python main.py --mode track --num_iterations 500

# Lower learning rate
python main.py --mode track --learning_rate 0.005
```

### Image Format Issues
```python
# Preprocess your image to binary mask
import cv2
img = cv2.imread('photo.jpg', cv2.IMREAD_GRAYSCALE)
_, mask = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
cv2.imwrite('mask.jpg', mask)

# Then use the mask
python main.py --mode track --target_image mask.jpg ...
```

---

## 📈 Expected Performance

| Hardware | Baking Time | Tracking Time |
|----------|-------------|---------------|
| RTX 3080 | 8 min | 2 min |
| RTX 2060 | 15 min | 4 min |
| CPU (16 cores) | 45 min | 15 min |

---

## 🎓 Next Steps

1. **Read the full README.md** for architecture details
2. **Run test_system.py** to verify your setup
3. **Edit config.json** to customize defaults
4. **Check examples/** folder (if available) for sample data

---

## 💡 Pro Tips

1. **Reuse baked models**: Bake once, track many photos
2. **Batch processing**: Write a script to loop over multiple photos
3. **Good initialization**: Better initial pose = faster convergence
4. **Target masks**: Binary silhouettes work better than photos
5. **Resolution**: 256×256 is usually sufficient, 512×512 for high precision

---

## 📞 Need Help?

- Check **README.md** for detailed documentation
- Run **python test_system.py** to diagnose issues
- Review error messages carefully
- Verify input file formats (.obj, .stl for mesh; .jpg, .png for images)

---

**Happy tracking! 🦷✨**
