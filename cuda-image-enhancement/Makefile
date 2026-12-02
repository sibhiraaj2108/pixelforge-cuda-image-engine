NVCC ?= nvcc

CUDA_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.[:space:]')

ARCH_FLAG = $(if $(strip $(CUDA_ARCH)),-arch=sm_$(CUDA_ARCH),)

OPENCV = $(shell pkg-config --cflags --libs opencv4)

TARGET = image_processor

SOURCES = src/main.cu src/image_processing.cu src/cpu_processing.cpp

HEADERS = src/image_processing.h src/cpu_processing.h

.PHONY: all build run clean

all: build

build: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS) Makefile
	$(NVCC) -std=c++17 -O3 $(ARCH_FLAG) $(SOURCES) $(OPENCV) -o $(TARGET)

run:
	bash run.sh

clean:
	rm -f $(TARGET)
