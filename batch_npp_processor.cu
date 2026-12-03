// Copyright 2026 Coursera CUDA at Scale Capstone Project.
// Batch GPU Image Processor combining NVIDIA Performance Primitives (NPP)
// 2D Box Filtering with a custom CUDA contrast-enhancement kernel.

#include <Exceptions.h>
#include <ImageIO.h>
#include <ImagesCPU.h>
#include <ImagesNPP.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <helper_cuda.h>
#include <npp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultMaskSize = 5;
constexpr float kDefaultContrastGain = 1.15f;
constexpr int kBlockDimX = 16;
constexpr int kBlockDimY = 16;

struct AppConfig {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  int mask_size = kDefaultMaskSize;
  float contrast_gain = kDefaultContrastGain;
};

// Custom CUDA kernel that applies linear contrast scaling around midpoint 128
// to an 8-bit single-channel GPU image buffer in-place.
__global__ void EnhanceContrastKernel(Npp8u* image_data, int pitch, int width,
                                      int height, float gain) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    Npp8u* row = reinterpret_cast<Npp8u*>(
        reinterpret_cast<char*>(image_data) + y * pitch);
    float pixel = static_cast<float>(row[x]);
    float adjusted = (pixel - 128.0f) * gain + 128.0f;
    adjusted = fminf(fmaxf(adjusted, 0.0f), 255.0f);
    row[x] = static_cast<Npp8u>(adjusted);
  }
}

void PrintUsage(const char* program_name) {
  std::cout << "Usage: " << program_name
            << " [--input_dir <dir>] [--output_dir <dir>]"
            << " [--mask_size <odd_int>] [--gain <float>]\n";
}

AppConfig ParseArguments(int argc, char* argv[]) {
  AppConfig config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else if (arg == "--input_dir" && i + 1 < argc) {
      config.input_dir = argv[++i];
    } else if (arg == "--output_dir" && i + 1 < argc) {
      config.output_dir = argv[++i];
    } else if (arg == "--mask_size" && i + 1 < argc) {
      config.mask_size = std::atoi(argv[++i]);
      if (config.mask_size < 3 || config.mask_size % 2 == 0) {
        std::cerr << "Error: --mask_size must be an odd integer >= 3.\n";
        std::exit(EXIT_FAILURE);
      }
    } else if (arg == "--gain" && i + 1 < argc) {
      config.contrast_gain = static_cast<float>(std::atof(argv[++i]));
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      PrintUsage(argv[0]);
      std::exit(EXIT_FAILURE);
    }
  }
  return config;
}

bool HasPgmExtension(const std::string& filename) {
  if (filename.size() < 4) return false;
  std::string ext = filename.substr(filename.size() - 4);
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  return ext == ".pgm";
}

std::vector<std::string> ListPgmFiles(const std::string& directory) {
  std::vector<std::string> files;
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) {
    std::cerr << "Error: Unable to open directory: " << directory << "\n";
    std::exit(EXIT_FAILURE);
  }
  struct dirent* entry = nullptr;
  while ((entry = readdir(dir)) != nullptr) {
    std::string name = entry->d_name;
    if (HasPgmExtension(name)) {
      files.push_back(name);
    }
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

float ProcessSingleImage(const std::string& input_path,
                         const std::string& output_path, int mask_size,
                         float gain) {
  npp::ImageCPU_8u_C1 host_src;
  npp::loadImage(input_path, host_src);

  cudaEvent_t start_event, stop_event;
  cudaEventCreate(&start_event);
  cudaEventCreate(&stop_event);
  cudaEventRecord(start_event, 0);

  // Upload host image to GPU device memory
  npp::ImageNPP_8u_C1 device_src(host_src);

  NppiSize src_size = {static_cast<int>(device_src.width()),
                       static_cast<int>(device_src.height())};
  NppiPoint src_offset = {0, 0};
  NppiSize roi_size = {static_cast<int>(device_src.width()),
                       static_cast<int>(device_src.height())};
  NppiSize mask = {mask_size, mask_size};
  NppiPoint anchor = {mask_size / 2, mask_size / 2};

  npp::ImageNPP_8u_C1 device_dst(roi_size.width, roi_size.height);

  // Stage 1: GPU 2D Box Filter using NVIDIA NPP
  NPP_CHECK_NPP(nppiFilterBoxBorder_8u_C1R(
      device_src.data(), device_src.pitch(), src_size, src_offset,
      device_dst.data(), device_dst.pitch(), roi_size, mask, anchor,
      NPP_BORDER_REPLICATE));

  // Stage 2: Custom CUDA Contrast Enhancement Kernel
  dim3 block_dim(kBlockDimX, kBlockDimY);
  dim3 grid_dim((roi_size.width + block_dim.x - 1) / block_dim.x,
                (roi_size.height + block_dim.y - 1) / block_dim.y);
  EnhanceContrastKernel<<<grid_dim, block_dim>>>(
      device_dst.data(), device_dst.pitch(), roi_size.width, roi_size.height,
      gain);
  cudaDeviceSynchronize();

  // Copy result back to host memory
  npp::ImageCPU_8u_C1 host_dst(device_dst.size());
  device_dst.copyTo(host_dst.data(), host_dst.pitch());

  cudaEventRecord(stop_event, 0);
  cudaEventSynchronize(stop_event);
  float elapsed_ms = 0.0f;
  cudaEventElapsedTime(&elapsed_ms, start_event, stop_event);

  saveImage(output_path, host_dst);

  cudaEventDestroy(start_event);
  cudaEventDestroy(stop_event);

  return elapsed_ms;
}

}  // namespace

int main(int argc, char* argv[]) {
  AppConfig config = ParseArguments(argc, argv);

  int device_id = findCudaDevice(argc, const_cast<const char**>(argv));
  cudaDeviceProp device_prop;
  cudaGetDeviceProperties(&device_prop, device_id);
  const NppLibraryVersion* npp_ver = nppGetLibVersion();

  std::cout << "=== Batch GPU Image Processing Pipeline (NPP + CUDA) ===\n";
  std::cout << "GPU Device   : " << device_prop.name << "\n";
  std::cout << "NPP Version  : " << npp_ver->major << "." << npp_ver->minor
            << "." << npp_ver->build << "\n";
  std::cout << "Input Dir    : " << config.input_dir << "\n";
  std::cout << "Output Dir   : " << config.output_dir << "\n";
  std::cout << "Box Mask     : " << config.mask_size << "x"
            << config.mask_size << "\n";
  std::cout << "Contrast Gain: " << config.contrast_gain << "\n\n";

  std::vector<std::string> files = ListPgmFiles(config.input_dir);
  if (files.empty()) {
    std::cerr << "No .pgm images found in " << config.input_dir << "\n";
    return EXIT_FAILURE;
  }

  float total_gpu_ms = 0.0f;
  long long total_pixels = 0;

  try {
    for (size_t i = 0; i < files.size(); ++i) {
      std::string in_path = config.input_dir + "/" + files[i];
      std::string out_path = config.output_dir + "/processed_" + files[i];

      float ms = ProcessSingleImage(in_path, out_path, config.mask_size,
                                    config.contrast_gain);
      total_gpu_ms += ms;
      total_pixels += 512LL * 512LL;

      std::cout << "[" << (i + 1) << "/" << files.size() << "] Processed "
                << files[i] << " -> processed_" << files[i] << " (" << ms
                << " ms)\n";
    }
  } catch (const npp::Exception& ex) {
    std::cerr << "NPP Exception: " << ex << "\n";
    return EXIT_FAILURE;
  }

  std::cout << "\n=== Batch Execution Summary ===\n";
  std::cout << "Total Images Processed : " << files.size() << "\n";
  std::cout << "Total Pixels Processed : " << total_pixels << "\n";
  std::cout << "Total GPU Pipeline Time: " << total_gpu_ms << " ms\n";
  std::cout << "Average Time Per Image : "
            << (total_gpu_ms / static_cast<float>(files.size())) << " ms\n";

  return EXIT_SUCCESS;
}
