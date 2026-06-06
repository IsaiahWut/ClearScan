export PATH := /usr/local/cuda-13/bin:$(PATH)

NVCC        = nvcc
ifeq (,$(shell which ncu))
NVCC_FLAGS  = -O3 -arch=sm_80
else
NVCC_FLAGS  = -O3 -arch=sm_80
endif

OPENCV_FLAGS = -I/usr/include/opencv4 $(shell pkg-config --libs opencv4)
LD_FLAGS     = -lcudart

EXE = clearscan
OBJ = main.o filters.o

default: $(EXE)

main.o: src/main.cu include/filters.h
	$(NVCC) -c -o $@ src/main.cu $(NVCC_FLAGS) -I./include -I./include/stb $(OPENCV_FLAGS)

filters.o: src/filters.cu include/filters.h
	$(NVCC) -c -o $@ src/filters.cu $(NVCC_FLAGS) -I./include $(OPENCV_FLAGS)

$(EXE): $(OBJ)
	$(NVCC) $(OBJ) -o $(EXE) $(LD_FLAGS) $(OPENCV_FLAGS)

clean:
	rm -rf *.o $(EXE) output/*.png