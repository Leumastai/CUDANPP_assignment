################################################################################
# Makefile for CUDA NPP Cartoon Image Processing
################################################################################

# Path to CUDA Toolkit
CONDA_CUDA ?= /home/alijoe/anaconda3/lib/python3.12/site-packages/nvidia/cu13
NVCC = $(CONDA_CUDA)/bin/nvcc

# Compilation Flags
CXXFLAGS = -std=c++17 -O3 -diag-suppress 611
INCLUDES = -Iinclude -I$(CONDA_CUDA)/include -I/usr/include $(shell pkg-config --cflags opencv4)
LDFLAGS  = -L$(CONDA_CUDA)/lib -L/usr/lib64 \
           -lcudart -lnppc -lnppisu -lnppif -lnppig -lnppicc -lnppial -lnppidei -lnppist \
           $(shell pkg-config --libs opencv4)

# Directories
SRC_DIR  = src
BIN_DIR  = bin
DATA_DIR = data
OUTPUT_DIR = $(DATA_DIR)/output

# Target executable
TARGET = $(BIN_DIR)/cartoonNPP
SRC    = $(SRC_DIR)/cartoonNPP.cu

.PHONY: all clean run run-all help

all: $(TARGET)

$(TARGET): $(SRC)
	@mkdir -p $(BIN_DIR)
	@echo "Building $@ with NVCC from $(CONDA_CUDA)..."
	$(NVCC) $(CXXFLAGS) $(INCLUDES) $(SRC) -o $(TARGET) $(LDFLAGS)
	@echo "Build complete: $(TARGET)"

# Run on default image (Lena.png)
run: $(TARGET)
	@mkdir -p $(OUTPUT_DIR)
	./$(TARGET) --input $(DATA_DIR)/Lena.png --output $(OUTPUT_DIR) --benchmark

# Run batch processing on all images in data/ (Lena + face database)
run-all: $(TARGET)
	@mkdir -p $(OUTPUT_DIR)
	./$(TARGET) --all --output $(OUTPUT_DIR) --benchmark

clean:
	@echo "Cleaning binaries..."
	rm -rf $(BIN_DIR)/*

help:
	@echo "Available make targets:"
	@echo "  make         - Build the cartoonNPP application"
	@echo "  make run     - Run cartoon processing on Lena.png with benchmarking"
	@echo "  make run-all - Run batch cartoon processing on all images in data/"
	@echo "  make clean   - Remove compiled binaries in bin/"
	@echo "  make help    - Display this help message"
