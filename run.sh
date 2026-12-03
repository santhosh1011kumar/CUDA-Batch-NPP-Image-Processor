#!/usr/bin/env bash
set -e

mkdir -p data/input data/output

# Generate 120 test images from sample_input.pgm if data/input is empty
if [ -z "$(ls -A data/input/*.pgm 2>/dev/null)" ]; then
  echo "Generating 120 PGM images in data/input..."
  for i in $(seq -w 1 120); do
    cp sample_outputs/sample_input.pgm "data/input/image_${i}.pgm"
  done
fi

make clean
make all
./batch_npp_processor --input_dir data/input --output_dir data/output --mask_size 5 --gain 1.15 | tee execution_proof.log
