# Cartoon Image Processing using CUDA NPP and Custom GPU Kernels

## Overview

This project implements a **Cartoon Image Processing Pipeline** utilizing the **NVIDIA Performance Primitives (NPP)** library and **custom CUDA kernels**. The application transforms input images—including 3-channel color images and 1-channel grayscale face images from the Carnegie Mellon Face Database in `data/faces/` into stylized cartoon/comic-book illustrations.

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

### 2. Gaussian Smoothing (NPP)

### 3. Gradient Calculation (NPP)

### 4. Custom CUDA Kernel: Gradient Magnitude & Edge Thresholding

### 5. Custom CUDA Kernel: Morphological Line Thickening (Optional)

### 6. Shading Smoothing (NPP)

### 7. Custom CUDA Kernel: Cel-Shading & Cartoon Compositing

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
