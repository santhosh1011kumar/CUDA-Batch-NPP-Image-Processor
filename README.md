# CUDA Batch Image Processing Pipeline (NVIDIA NPP + Custom CUDA Kernel)

## Overview
This project implements a high-throughput GPU batch image-processing pipeline using NVIDIA Performance Primitives (NPP) and a custom CUDA kernel. In a single execution, it processes 120 grayscale images (512x512 pixels each, >31.4 million pixels total) through a two-stage GPU pipeline:
1. 2D Box Filter (nppiFilterBoxBorder_8u_C1R): Smooths spatial noise using replicated border handling on the GPU.
2. Custom CUDA Contrast Enhancement Kernel (EnhanceContrastKernel): Applies parallel per-pixel linear contrast scaling around the intensity midpoint (128.0) directly in device memory.

## Repository Structure
- batch_npp_processor.cu: Main CUDA/NPP C++ source code adhering to the Google C++ Style Guide.
- Makefile: Build configuration linking nvcc, NPP static libraries, and FreeImage.
- run.sh: Automated script that prepares 120 input images, builds the executable, runs the batch pipeline, and records execution_proof.log.
- execution_proof.log: Complete execution log demonstrating 120 images processed in a single run with per-image and aggregate CUDA event timings.
- sample_outputs/: Sample input and GPU-processed output .pgm images.

## Command-Line Interface (CLI)
./batch_npp_processor [--input_dir <dir>] [--output_dir <dir>] [--mask_size <odd_int>] [--gain <float>]

- --input_dir: Directory containing .pgm input images (default: data/input).
- --output_dir: Directory where filtered output images are written (default: data/output).
- --mask_size: Odd integer kernel dimension for the NPP box filter (default: 5).
- --gain: Floating-point contrast multiplier for the custom CUDA kernel (default: 1.15).

## Build and Run
Run the automated pipeline:
    bash run.sh

Or build and run manually:
    make all
    ./batch_npp_processor --input_dir data/input --output_dir data/output --mask_size 5 --gain 1.15
