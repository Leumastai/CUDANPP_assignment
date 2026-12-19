# Cartoon Image Processing using CUDA NPP and Custom GPU Kernels

## Overview

This project implements a high-performance **Cartoon Image Processing Pipeline** utilizing the **NVIDIA Performance Primitives (NPP)** library and **custom CUDA kernels**. The application transforms input images—including 3-channel color images (such as `Lena.png`) and 1-channel grayscale face images (from the Carnegie Mellon Face Database in `data/faces/`)—into stylized cartoon/comic-book illustrations.

The processed images are automatically saved to `data/output/`.

---

## Processing Pipeline

The cartoonization effect combines noise filtering, edge extraction, color quantization (cel-shading), and line art compositing. The workload is partitioned between NPP primitives and custom CUDA kernels for maximum GPU performance:

```
                          Input Image (Host)
                                  │
                          [cudaMemcpy2D]
                                  ▼
                        Device Source Buffer
                     ┌────────────┴────────────┐
                     ▼                         ▼
            [Edge Detection Pipeline]  [Color Simplification]
                     │                         │
     1. NPP nppiColorToGray (if 3-ch)  5. NPP nppiFilterGaussBorder
                     │                    (smooth color/shading)
     2. NPP nppiFilterGaussBorder              │
        (Gaussian noise reduction)             │
                     │                         │
     3. NPP nppiFilterSobelHoriz/Vert          │
        (Gx, Gy gradient computation)          │
                     │                         │
     4. Custom CUDA Kernel:                    │
        Euclidean Gradient Magnitude           │
        + Adaptive Thresholding                │
        (+ Optional Line Thickening)           │
                     │                         │
                     └────────────┬────────────┘
                                  ▼
                        6. Custom CUDA Kernel:
                       Cel-Shading Posterization
                     + Cartoon Outline Overlay
                                  ▼
                         [cudaMemcpy2D]
                                  ▼
                         Output Image (Host)
                         (data/output/...)
```

### 1. Grayscale Conversion (NPP)
For color images (3-channel BGR), the image is converted to grayscale on device using `nppiColorToGray_8u_C3C1R_Ctx` with standard CCIR601 luminance coefficients ($0.114 B + 0.587 G + 0.299 R$). For grayscale images, this step is bypassed.

### 2. Gaussian Smoothing (NPP)
A $5 \times 5$ Gaussian blur kernel is applied via `nppiFilterGaussBorder_8u_C1R_Ctx` to eliminate high-frequency texture noise while preserving salient edges.

### 3. Gradient Calculation (NPP)
Horizontal and vertical Sobel filters are computed using `nppiFilterSobelHorizBorder_8u16s_C1R_Ctx` and `nppiFilterSobelVertBorder_8u16s_C1R_Ctx`, producing 16-bit signed gradient outputs ($G_x$ and $G_y$).

### 4. Custom CUDA Kernel: Gradient Magnitude & Edge Thresholding
A custom CUDA kernel computes the Euclidean edge gradient magnitude:
$$\text{Mag} = \sqrt{G_x^2 + G_y^2}$$
Pixels where $\text{Mag} \ge \text{threshold}$ are mapped to black ink outlines ($0$), and non-edge pixels to background ($255$).

### 5. Custom CUDA Kernel: Morphological Line Thickening (Optional)
A custom 2D min-filter kernel can dilate the ink contours to produce bolder comic-style outlines.

### 6. Shading Smoothing (NPP)
A Gaussian filter is applied to the color channels (`nppiFilterGaussBorder_8u_C3R_Ctx`) or grayscale intensity (`nppiFilterGaussBorder_8u_C1R_Ctx`) to soften tone transitions prior to cel-shading.

### 7. Custom CUDA Kernel: Cel-Shading & Cartoon Compositing
A custom CUDA kernel posterizes continuous colors/intensities into discrete tone steps:
$$q(v) = \min\left(255, \left\lfloor \frac{v}{\Delta} \right\rfloor \cdot \Delta + \frac{\Delta}{2}\right)$$
where $\Delta = \frac{256}{\text{numLevels}}$. Edge pixels are overridden with black cartoon ink ($0, 0, 0$), producing the finished cartoon image.

---

## Code Organization

```
.
├── Makefile              # Build automation for NVCC, NPP, and OpenCV
├── INSTALL               # Installation & environment instructions
├── README.md             # Project documentation
├── run.sh                # Execution script
├── bin/                  # Compiled binary executables (cartoonNPP)
├── data/                 # Input datasets
│   ├── Lena.png          # High-resolution color test image
│   ├── faces/            # Face database (.pgm grayscale images)
│   └── output/           # Destination for processed cartoon images
├── include/              # Header files
└── src/                  # Source files
    └── cartoonNPP.cu     # Core application: NPP pipeline & CUDA kernels
```

---

## Build Instructions

Build using `make` (utilizing the configured CUDA toolkit at `CONDA_CUDA`):

```bash
make
```

To clean build artifacts:

```bash
make clean
```

---

## Running the Application

### Default Execution
Processes `data/Lena.png` with performance benchmarking:

```bash
make run
# or
./run.sh
```

### Process All Images (Batch Mode)
Recursively processes `Lena.png` and all face images in `data/faces/`:

```bash
make run-all
# or
./run.sh --all
```

### Command Line Options

```bash
./bin/cartoonNPP [options]

Options:
  --input <path>           Input image file or directory (default: data/Lena.png)
  --output <path>          Output image file or directory (default: data/output)
  --all                    Process all images in data/ directory
  --threshold <float>      Sobel edge sensitivity threshold (default: 80.0)
  --levels <int>           Posterization / cel-shading levels (default: 8)
  --edge-thickness <int>   Outline thickness 1 (default) or 2 (thick)
  --benchmark              Display detailed GPU execution timing breakdown
  --help                   Display usage information
```

### Example: Processing a Grayscale Face Image
```bash
./bin/cartoonNPP --input data/faces/an2i/an2i_straight_neutral_open.pgm \
                 --output data/output/an2i_cartoon.pgm \
                 --threshold 75.0 \
                 --levels 6 \
                 --benchmark
```

---

## Benchmark & Performance (NVIDIA RTX 4060)

Execution timings recorded using CUDA Events on `data/Lena.png` ($1666 \times 1250$, 3 channels):

| Stage | Implementation | Time (ms) |
|---|---|---|
| Host-to-Device Transfer | `cudaMemcpy2D` | ~1.00 ms |
| Color to Grayscale | NPP `nppiColorToGray_8u_C3C1R_Ctx` | ~0.41 ms |
| Grayscale Gaussian Filter | NPP `nppiFilterGaussBorder_8u_C1R_Ctx` | ~7.20 ms |
| Sobel Horizontal & Vertical | NPP `nppiFilterSobel_8u16s_C1R_Ctx` | ~1.37 ms |
| Edge Magnitude & Threshold | **Custom CUDA Kernel** | ~0.17 ms |
| Color Gaussian Smoothing | NPP `nppiFilterGaussBorder_8u_C3R_Ctx` | ~0.15 ms |
| Posterize & Cartoon Composite | **Custom CUDA Kernel** | ~0.05 ms |
| Device-to-Host Transfer | `cudaMemcpy2D` | ~1.25 ms |
| **Total GPU Pipeline** | | **~11.60 ms** |
