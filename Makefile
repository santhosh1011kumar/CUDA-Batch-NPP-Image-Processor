NVCC ?= nvcc
NVCC_FLAGS = -O2 -std=c++17
INCLUDES = -I../Common -I../Common/UtilNPP -I/usr/local/cuda/include
LIBS = -lnppisu_static -lnppif_static -lnppc_static -lculibos -lfreeimage

TARGET = batch_npp_processor
SRC = batch_npp_processor.cu

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $(SRC) -o $(TARGET) $(LIBS)

run: $(TARGET)
	./$(TARGET) --input_dir data/input --output_dir data/output --mask_size 5 --gain 1.15

clean:
	rm -f $(TARGET)
