ARCH ?= sm_75
all: bin/portfolio_cpu bin/portfolio_gpu
bin/portfolio_cpu: src/portfolio_cpu.cpp src/po_core.h ; mkdir -p bin && g++ -O3 -march=native -fopenmp -std=c++17 $< -o $@
bin/portfolio_gpu: src/portfolio_gpu.cu src/po_core.h ; mkdir -p bin && nvcc -O3 -std=c++17 -arch=$(ARCH) -lineinfo $< -o $@
clean: ; rm -rf bin
