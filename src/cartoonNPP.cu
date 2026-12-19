/*
 * Cartoon Image Processing using NVIDIA Performance Primitives (NPP) & Custom CUDA Kernels
 *
 * Pipeline:
 *  1. Color to Grayscale Conversion (NPP: nppiColorToGray_8u_C3C1R_Ctx)
 *  2. Noise Reduction via Gaussian Filter (NPP: nppiFilterGaussBorder_8u_C1R_Ctx / nppiFilterGaussBorder_8u_C3R_Ctx)
 *  3. Edge Detection via Sobel Filters (NPP: nppiFilterSobelHorizBorder_8u16s_C1R_Ctx & nppiFilterSobelVertBorder_8u16s_C1R_Ctx)
 *  4. Custom CUDA Kernel: Gradient Magnitude & Edge Thresholding
 *  5. Custom CUDA Kernel: Edge Thickening / Line Art Morphology
 *  6. Custom CUDA Kernel: Cel-Shading Posterization (Quantization) & Cartoon Compositing
 */

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <filesystem>
#include <chrono>
#include <cstring>
#include <cmath>

#include <cuda_runtime.h>
#include <npp.h>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "[CUDA ERROR] " << __FILE__ << ":" << __LINE__ \
                  << " - " << cudaGetErrorString(err) << " (code: " << err << ")" << std::endl; \
        return false; \
    } \
} while(0)

#define CHECK_NPP(call) do { \
    NppStatus st = (call); \
    if (st != NPP_SUCCESS) { \
        std::cerr << "[NPP ERROR] " << __FILE__ << ":" << __LINE__ \
                  << " - error code: " << st << std::endl; \
        return false; \
    } \
} while(0)

struct CartoonParams {
    float edgeThreshold = 80.0f;     // Edge detection sensitivity
    int numLevels = 8;               // Quantization / posterization color levels
    int edgeThickness = 1;          // Outline thickness (1: 1px, 2: dilated)
    bool benchmark = false;          // Print per-stage timing
};

struct StageTiming {
    float uploadMs = 0.0f;
    float grayMs = 0.0f;
    float blurMs = 0.0f;
    float sobelMs = 0.0f;
    float edgeKernelMs = 0.0f;
    float colorBlurMs = 0.0f;
    float compositeKernelMs = 0.0f;
    float downloadMs = 0.0f;
    float totalMs = 0.0f;
};

// Initialize NPP Stream Context with device capability attributes
void initNppStreamContext(NppStreamContext &ctx, cudaStream_t stream = 0) {
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.hStream = stream;
    cudaGetDevice(&ctx.nCudaDeviceId);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId);
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;
    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                           cudaDevAttrComputeCapabilityMajor, ctx.nCudaDeviceId);
    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                           cudaDevAttrComputeCapabilityMinor, ctx.nCudaDeviceId);
    if (stream != 0) {
        cudaStreamGetFlags(stream, &ctx.nStreamFlags);
    } else {
        ctx.nStreamFlags = 0;
    }
}

// -----------------------------------------------------------------------------
// Custom CUDA Kernels
// -----------------------------------------------------------------------------

/**
 * CUDA Kernel 1: Computes Euclidean gradient magnitude from Sobel horizontal
 * and vertical gradients (16-bit signed), and thresholds to create an edge map.
 * In this edge map: 0 = edge (black outline), 255 = non-edge.
 */
__global__ void kernelComputeEdgeMagnitudeAndThreshold(
    const Npp16s * __restrict__ d_gx, int stepGx,
    const Npp16s * __restrict__ d_gy, int stepGy,
    Npp8u * __restrict__ d_edgeMask, int stepMask,
    int width, int height, float threshold)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const Npp16s *rowGx = (const Npp16s*)((const char*)d_gx + y * stepGx);
        const Npp16s *rowGy = (const Npp16s*)((const char*)d_gy + y * stepGy);
        Npp8u *rowMask = (Npp8u*)((char*)d_edgeMask + y * stepMask);

        float gx = (float)rowGx[x];
        float gy = (float)rowGy[x];
        float mag = sqrtf(gx * gx + gy * gy);

        // 0 for edge (black ink line), 255 for non-edge
        rowMask[x] = (mag >= threshold) ? 0 : 255;
    }
}

/**
 * CUDA Kernel 2: Edge Thickening (Min-Filter morphology).
 * Expands black ink lines (value 0) into neighboring pixels for bold cartoon art.
 */
__global__ void kernelThickenEdges(
    const Npp8u * __restrict__ d_srcMask, int stepSrc,
    Npp8u * __restrict__ d_dstMask, int stepDst,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        Npp8u minVal = 255;
        for (int dy = -1; dy <= 1; ++dy) {
            int ny = min(max(y + dy, 0), height - 1);
            const Npp8u *row = (const Npp8u*)((const char*)d_srcMask + ny * stepSrc);
            for (int dx = -1; dx <= 1; ++dx) {
                int nx = min(max(x + dx, 0), width - 1);
                Npp8u val = row[nx];
                if (val < minVal) {
                    minVal = val;
                }
            }
        }
        Npp8u *rowDst = (Npp8u*)((char*)d_dstMask + y * stepDst);
        rowDst[x] = minVal;
    }
}

/**
 * CUDA Kernel 3: 3-Channel Color Quantization (Posterization) and Cartoon Compositing.
 * Quantizes colors into discrete tone intervals and overlays edge outlines.
 */
__global__ void kernelQuantizeAndCompositeC3(
    const Npp8u * __restrict__ d_colorSrc, int stepColor,
    const Npp8u * __restrict__ d_edgeMask, int stepMask,
    Npp8u * __restrict__ d_dst, int stepDst,
    int width, int height, int numLevels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const Npp8u *rowColor = (const Npp8u*)((const char*)d_colorSrc + y * stepColor);
        const Npp8u *rowMask = (const Npp8u*)((char*)d_edgeMask + y * stepMask);
        Npp8u *rowDst = (Npp8u*)((char*)d_dst + y * stepDst);

        Npp8u edge = rowMask[x];
        int levelStep = 256 / numLevels;
        int halfStep = levelStep / 2;

        if (edge == 0) {
            // Edge pixel: Black ink line
            rowDst[x * 3 + 0] = 0;
            rowDst[x * 3 + 1] = 0;
            rowDst[x * 3 + 2] = 0;
        } else {
            // Posterized color channels
            for (int c = 0; c < 3; ++c) {
                int v = rowColor[x * 3 + c];
                int q = (v / levelStep) * levelStep + halfStep;
                if (q > 255) q = 255;
                rowDst[x * 3 + c] = (Npp8u)q;
            }
        }
    }
}

/**
 * CUDA Kernel 4: 1-Channel Grayscale Quantization (Posterization) and Cartoon Compositing.
 * Quantizes grayscale into discrete tone levels and overlays edge outlines.
 */
__global__ void kernelQuantizeAndCompositeC1(
    const Npp8u * __restrict__ d_graySrc, int stepGray,
    const Npp8u * __restrict__ d_edgeMask, int stepMask,
    Npp8u * __restrict__ d_dst, int stepDst,
    int width, int height, int numLevels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const Npp8u *rowGray = (const Npp8u*)((const char*)d_graySrc + y * stepGray);
        const Npp8u *rowMask = (const Npp8u*)((char*)d_edgeMask + y * stepMask);
        Npp8u *rowDst = (Npp8u*)((char*)d_dst + y * stepDst);

        Npp8u edge = rowMask[x];
        int levelStep = 256 / numLevels;
        int halfStep = levelStep / 2;

        if (edge == 0) {
            // Edge pixel: Black ink line
            rowDst[x] = 0;
        } else {
            int v = rowGray[x];
            int q = (v / levelStep) * levelStep + halfStep;
            if (q > 255) q = 255;
            rowDst[x] = (Npp8u)q;
        }
    }
}

// -----------------------------------------------------------------------------
// Core Cartoon Processing Pipeline
// -----------------------------------------------------------------------------

bool processCartoonGPU(
    const cv::Mat &inputMat,
    cv::Mat &outputMat,
    const CartoonParams &params,
    StageTiming *timing = nullptr)
{
    if (inputMat.empty()) {
        std::cerr << "Error: Input image matrix is empty." << std::endl;
        return false;
    }

    int width = inputMat.cols;
    int height = inputMat.rows;
    int channels = inputMat.channels();

    if (channels != 1 && channels != 3) {
        std::cerr << "Error: Only 1-channel grayscale or 3-channel BGR images supported (got "
                  << channels << " channels)." << std::endl;
        return false;
    }

    NppiSize roi = {width, height};
    NppiPoint offset = {0, 0};

    NppStreamContext ctx;
    initNppStreamContext(ctx);

    // Setup timing events
    cudaEvent_t evStart, evUpload, evGray, evBlur, evSobel, evEdgeKernel, evColorBlur, evComposite, evDownload;
    if (params.benchmark && timing != nullptr) {
        cudaEventCreate(&evStart);
        cudaEventCreate(&evUpload);
        cudaEventCreate(&evGray);
        cudaEventCreate(&evBlur);
        cudaEventCreate(&evSobel);
        cudaEventCreate(&evEdgeKernel);
        cudaEventCreate(&evColorBlur);
        cudaEventCreate(&evComposite);
        cudaEventCreate(&evDownload);
        cudaEventRecord(evStart);
    }

    // Allocate GPU buffers via NPP
    int stepSrc = 0, stepDst = 0;
    int stepGray = 0, stepGrayBlur = 0, stepGx = 0, stepGy = 0, stepMask = 0;
    int stepSmooth = 0;

    Npp8u *d_src = nullptr;
    Npp8u *d_dst = nullptr;
    Npp8u *d_gray = nullptr;
    Npp8u *d_grayBlur = nullptr;
    Npp16s *d_gx = nullptr;
    Npp16s *d_gy = nullptr;
    Npp8u *d_edgeMask = nullptr;
    Npp8u *d_edgeThick = nullptr;
    Npp8u *d_smooth = nullptr;

    if (channels == 3) {
        d_src = nppiMalloc_8u_C3(width, height, &stepSrc);
        d_dst = nppiMalloc_8u_C3(width, height, &stepDst);
        d_smooth = nppiMalloc_8u_C3(width, height, &stepSmooth);
    } else {
        d_src = nppiMalloc_8u_C1(width, height, &stepSrc);
        d_dst = nppiMalloc_8u_C1(width, height, &stepDst);
        d_smooth = nppiMalloc_8u_C1(width, height, &stepSmooth);
    }

    d_gray = nppiMalloc_8u_C1(width, height, &stepGray);
    d_grayBlur = nppiMalloc_8u_C1(width, height, &stepGrayBlur);
    d_gx = nppiMalloc_16s_C1(width, height, &stepGx);
    d_gy = nppiMalloc_16s_C1(width, height, &stepGy);
    d_edgeMask = nppiMalloc_8u_C1(width, height, &stepMask);
    if (params.edgeThickness > 1) {
        d_edgeThick = nppiMalloc_8u_C1(width, height, &stepMask);
    }

    // 1. Upload input image to Device memory
    CHECK_CUDA(cudaMemcpy2D(d_src, stepSrc, inputMat.data, inputMat.step,
                            width * channels, height, cudaMemcpyHostToDevice));
    if (params.benchmark && timing != nullptr) cudaEventRecord(evUpload);

    // 2. Grayscale Conversion using NPP
    if (channels == 3) {
        // Standard CCIR601 BGR to Gray coefficients
        Npp32f bgrCoeffs[3] = {0.114f, 0.587f, 0.299f};
        CHECK_NPP(nppiColorToGray_8u_C3C1R_Ctx(d_src, stepSrc, d_gray, stepGray, roi, bgrCoeffs, ctx));
    } else {
        // Already 1-channel: copy to d_gray
        CHECK_CUDA(cudaMemcpy2D(d_gray, stepGray, d_src, stepSrc, width, height, cudaMemcpyDeviceToDevice));
    }
    if (params.benchmark && timing != nullptr) cudaEventRecord(evGray);

    // 3. Gaussian Blur on Grayscale using NPP
    CHECK_NPP(nppiFilterGaussBorder_8u_C1R_Ctx(d_gray, stepGray, roi, offset,
                                              d_grayBlur, stepGrayBlur, roi,
                                              NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE, ctx));
    if (params.benchmark && timing != nullptr) cudaEventRecord(evBlur);

    // 4. Edge Detection using NPP Sobel (Horizontal and Vertical)
    CHECK_NPP(nppiFilterSobelHorizBorder_8u16s_C1R_Ctx(d_grayBlur, stepGrayBlur, roi, offset,
                                                      d_gx, stepGx, roi,
                                                      NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE, ctx));
    CHECK_NPP(nppiFilterSobelVertBorder_8u16s_C1R_Ctx(d_grayBlur, stepGrayBlur, roi, offset,
                                                     d_gy, stepGy, roi,
                                                     NPP_MASK_SIZE_3_X_3, NPP_BORDER_REPLICATE, ctx));
    if (params.benchmark && timing != nullptr) cudaEventRecord(evSobel);

    // 5. Custom CUDA Kernel: Edge Magnitude & Thresholding
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    kernelComputeEdgeMagnitudeAndThreshold<<<grid, block, 0, ctx.hStream>>>(
        d_gx, stepGx, d_gy, stepGy, d_edgeMask, stepMask, width, height, params.edgeThreshold);
    CHECK_CUDA(cudaGetLastError());

    // Optional Custom CUDA Kernel: Edge Thickening
    Npp8u *finalMask = d_edgeMask;
    if (params.edgeThickness > 1 && d_edgeThick != nullptr) {
        kernelThickenEdges<<<grid, block, 0, ctx.hStream>>>(
            d_edgeMask, stepMask, d_edgeThick, stepMask, width, height);
        CHECK_CUDA(cudaGetLastError());
        finalMask = d_edgeThick;
    }
    if (params.benchmark && timing != nullptr) cudaEventRecord(evEdgeKernel);

    // 6. Color / Shading Smoothing using NPP Gaussian Blur
    if (channels == 3) {
        CHECK_NPP(nppiFilterGaussBorder_8u_C3R_Ctx(d_src, stepSrc, roi, offset,
                                                  d_smooth, stepSmooth, roi,
                                                  NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE, ctx));
    } else {
        CHECK_NPP(nppiFilterGaussBorder_8u_C1R_Ctx(d_src, stepSrc, roi, offset,
                                                  d_smooth, stepSmooth, roi,
                                                  NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE, ctx));
    }
    if (params.benchmark && timing != nullptr) cudaEventRecord(evColorBlur);

    // 7. Custom CUDA Kernel: Quantization (Cel-Shading) & Cartoon Compositing
    if (channels == 3) {
        kernelQuantizeAndCompositeC3<<<grid, block, 0, ctx.hStream>>>(
            d_smooth, stepSmooth, finalMask, stepMask, d_dst, stepDst, width, height, params.numLevels);
    } else {
        kernelQuantizeAndCompositeC1<<<grid, block, 0, ctx.hStream>>>(
            d_smooth, stepSmooth, finalMask, stepMask, d_dst, stepDst, width, height, params.numLevels);
    }
    CHECK_CUDA(cudaGetLastError());
    if (params.benchmark && timing != nullptr) cudaEventRecord(evComposite);

    // 8. Download Result to CPU Host
    outputMat.create(height, width, (channels == 3) ? CV_8UC3 : CV_8UC1);
    CHECK_CUDA(cudaMemcpy2D(outputMat.data, outputMat.step, d_dst, stepDst,
                            width * channels, height, cudaMemcpyDeviceToHost));
    if (params.benchmark && timing != nullptr) {
        cudaEventRecord(evDownload);
        cudaEventSynchronize(evDownload);

        cudaEventElapsedTime(&timing->uploadMs, evStart, evUpload);
        cudaEventElapsedTime(&timing->grayMs, evUpload, evGray);
        cudaEventElapsedTime(&timing->blurMs, evGray, evBlur);
        cudaEventElapsedTime(&timing->sobelMs, evBlur, evSobel);
        cudaEventElapsedTime(&timing->edgeKernelMs, evSobel, evEdgeKernel);
        cudaEventElapsedTime(&timing->colorBlurMs, evEdgeKernel, evColorBlur);
        cudaEventElapsedTime(&timing->compositeKernelMs, evColorBlur, evComposite);
        cudaEventElapsedTime(&timing->downloadMs, evComposite, evDownload);
        cudaEventElapsedTime(&timing->totalMs, evStart, evDownload);

        cudaEventDestroy(evStart);
        cudaEventDestroy(evUpload);
        cudaEventDestroy(evGray);
        cudaEventDestroy(evBlur);
        cudaEventDestroy(evSobel);
        cudaEventDestroy(evEdgeKernel);
        cudaEventDestroy(evColorBlur);
        cudaEventDestroy(evComposite);
        cudaEventDestroy(evDownload);
    } else {
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // Clean up device memory
    if (d_src) nppiFree(d_src);
    if (d_dst) nppiFree(d_dst);
    if (d_smooth) nppiFree(d_smooth);
    if (d_gray) nppiFree(d_gray);
    if (d_grayBlur) nppiFree(d_grayBlur);
    if (d_gx) nppiFree(d_gx);
    if (d_gy) nppiFree(d_gy);
    if (d_edgeMask) nppiFree(d_edgeMask);
    if (d_edgeThick) nppiFree(d_edgeThick);

    return true;
}

// -----------------------------------------------------------------------------
// File Utilities and CLI Handling
// -----------------------------------------------------------------------------

void printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n\n"
              << "Options:\n"
              << "  --input <path>           Input image file or directory (default: data/Lena.png)\n"
              << "  --output <path>          Output image file or directory (default: data/output)\n"
              << "  --all                    Process all images in data/ directory (Lena + faces)\n"
              << "  --threshold <float>      Sobel edge sensitivity threshold (default: 80.0)\n"
              << "  --levels <int>           Posterization / cel-shading levels (default: 8)\n"
              << "  --edge-thickness <int>   Outline thickness 1 (default) or 2 (thick)\n"
              << "  --benchmark              Display detailed GPU execution timing\n"
              << "  --help                   Display this help message\n";
}

bool isImageFile(const fs::path &p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".pgm" || ext == ".bmp");
}

int main(int argc, char* argv[]) {
    std::cout << "========================================================\n"
              << " CUDA NPP Cartoon Image Processing Application\n"
              << "========================================================\n";

    std::string inputPath = "data/Lena.png";
    std::string outputPath = "data/output";
    bool processAll = false;
    CartoonParams params;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "--input" && i + 1 < argc) {
            inputPath = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            outputPath = argv[++i];
        } else if (arg == "--all") {
            processAll = true;
        } else if (arg == "--threshold" && i + 1 < argc) {
            params.edgeThreshold = std::stof(argv[++i]);
        } else if (arg == "--levels" && i + 1 < argc) {
            params.numLevels = std::stoi(argv[++i]);
        } else if (arg == "--edge-thickness" && i + 1 < argc) {
            params.edgeThickness = std::stoi(argv[++i]);
        } else if (arg == "--benchmark") {
            params.benchmark = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    // Print GPU & NPP information
    int deviceId = 0;
    cudaGetDevice(&deviceId);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, deviceId);
    const NppLibraryVersion *libVer = nppGetLibVersion();
    std::cout << "Using GPU: " << prop.name << " (Compute " << prop.major << "." << prop.minor << ")\n"
              << "NPP Version: " << libVer->major << "." << libVer->minor << "." << libVer->build << "\n"
              << "Parameters: edgeThreshold=" << params.edgeThreshold
              << ", numLevels=" << params.numLevels
              << ", edgeThickness=" << params.edgeThickness << "\n\n";

    std::vector<std::pair<fs::path, fs::path>> imageQueue;

    if (processAll) {
        fs::path dataDir = "data";
        if (!fs::exists(dataDir)) {
            std::cerr << "Error: Directory data/ does not exist.\n";
            return 1;
        }

        fs::path outDir = outputPath;
        fs::create_directories(outDir);

        for (const auto &entry : fs::recursive_directory_iterator(dataDir)) {
            if (entry.is_regular_file() && isImageFile(entry.path())) {
                fs::path rel = fs::relative(entry.path(), dataDir);
                // Skip files already in output directory
                if (rel.string().rfind("output", 0) == 0) continue;

                fs::path outFilePath = outDir / rel;
                // Preserve extension or change to .png for compatibility
                fs::create_directories(outFilePath.parent_path());
                imageQueue.emplace_back(entry.path(), outFilePath);
            }
        }
    } else {
        fs::path inPath(inputPath);
        if (!fs::exists(inPath)) {
            std::cerr << "Error: Input path " << inputPath << " not found.\n";
            return 1;
        }

        if (fs::is_directory(inPath)) {
            fs::path outDir = outputPath;
            fs::create_directories(outDir);
            for (const auto &entry : fs::recursive_directory_iterator(inPath)) {
                if (entry.is_regular_file() && isImageFile(entry.path())) {
                    fs::path rel = fs::relative(entry.path(), inPath);
                    fs::path outFilePath = outDir / rel;
                    fs::create_directories(outFilePath.parent_path());
                    imageQueue.emplace_back(entry.path(), outFilePath);
                }
            }
        } else {
            // Single file
            fs::path outPath(outputPath);
            if (fs::is_directory(outPath) || outPath.extension().empty()) {
                fs::create_directories(outPath);
                fs::path outName = inPath.stem().string() + "_cartoon" + inPath.extension().string();
                imageQueue.emplace_back(inPath, outPath / outName);
            } else {
                if (outPath.has_parent_path()) {
                    fs::create_directories(outPath.parent_path());
                }
                imageQueue.emplace_back(inPath, outPath);
            }
        }
    }

    std::cout << "Images queued for processing: " << imageQueue.size() << "\n\n";

    int processedCount = 0;
    int successCount = 0;
    double totalBatchTimeMs = 0.0;

    for (const auto &[inP, outP] : imageQueue) {
        std::cout << "[" << ++processedCount << "/" << imageQueue.size() << "] Processing: "
                  << inP.string() << " -> " << outP.string() << " ... ";
        std::cout.flush();

        cv::Mat inputImg = cv::imread(inP.string(), cv::IMREAD_UNCHANGED);
        if (inputImg.empty()) {
            std::cout << "FAILED (cannot read image)\n";
            continue;
        }

        // If RGBA, convert to BGR
        if (inputImg.channels() == 4) {
            cv::Mat bgr;
            cv::cvtColor(inputImg, bgr, cv::COLOR_BGRA2BGR);
            inputImg = bgr;
        }

        cv::Mat outputImg;
        StageTiming timing;
        bool ok = processCartoonGPU(inputImg, outputImg, params, params.benchmark ? &timing : nullptr);

        if (ok && !outputImg.empty()) {
            if (outP.has_parent_path()) {
                fs::create_directories(outP.parent_path());
            }
            if (cv::imwrite(outP.string(), outputImg)) {
                std::cout << "OK (" << inputImg.cols << "x" << inputImg.rows
                          << ", " << inputImg.channels() << "ch)\n";
                successCount++;
                if (params.benchmark) {
                    totalBatchTimeMs += timing.totalMs;
                    std::cout << std::fixed << std::setprecision(2)
                              << "    ├── Upload:            " << std::setw(6) << timing.uploadMs << " ms\n"
                              << "    ├── NPP ColorToGray:   " << std::setw(6) << timing.grayMs << " ms\n"
                              << "    ├── NPP Gauss Blur:    " << std::setw(6) << timing.blurMs << " ms\n"
                              << "    ├── NPP Sobel H & V:   " << std::setw(6) << timing.sobelMs << " ms\n"
                              << "    ├── Kernel Edge Mag:   " << std::setw(6) << timing.edgeKernelMs << " ms\n"
                              << "    ├── NPP Color Blur:    " << std::setw(6) << timing.colorBlurMs << " ms\n"
                              << "    ├── Kernel Quant/Comp: " << std::setw(6) << timing.compositeKernelMs << " ms\n"
                              << "    ├── Download:          " << std::setw(6) << timing.downloadMs << " ms\n"
                              << "    └── Total GPU time:    " << std::setw(6) << timing.totalMs << " ms\n";
                }
            } else {
                std::cout << "FAILED (cannot write output)\n";
            }
        } else {
            std::cout << "FAILED (pipeline error)\n";
        }
    }

    std::cout << "\n========================================================\n"
              << "Summary: Successfully processed " << successCount << " / " << imageQueue.size() << " images.\n";
    if (params.benchmark && successCount > 0) {
        std::cout << "Total GPU Pipeline Time: " << totalBatchTimeMs << " ms (avg "
                  << totalBatchTimeMs / successCount << " ms per image)\n";
    }
    std::cout << "Output saved in: " << outputPath << "\n"
              << "========================================================\n";

    return (successCount == (int)imageQueue.size()) ? 0 : 1;
}
