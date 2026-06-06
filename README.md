# ClearScan

Pipeline that takes raw X-ray image and produced enhanced version where bones are sharper, edges are more defined, and abnormalities are clear. 

The pipeline consists of:

1. Gaussian Blur
2. Histogram Equalization
3. Sharpening
4. Sobel Edge Detection

Each stage is implemented as a CUDA kernel and compared against an OpenCV CPU baseline.

Developed for CS/EE 147: GPU Programming at UC Riverside


# Demo Video

https://youtu.be/8CjhCsuPkCM

## Processing Pipeline

Input X-ray
     │
     ▼
Gaussian Blur
     │
     ▼
Histogram Equalization
     │
     ▼
Sharpening
     │
     ▼
Sobel Edge Detection
     │
     ▼
Enhanced Output

## Project Structure
```text
final-project-clearscan/
│
├── data/
│   └── X-ray input images
│
├── include/
│   ├── filters.h
│
├── output/
│   └── Generated outputs
│
├── src/
│   ├── filters.cu
│   ├── main.cu
│
├── Makefile
└── README.md
```

## Build

```bash
apptainer shell --nv /scratch/csee147/csee147env.sif

make clean
make

./clearscan data/BrokenBone1.jpg
```

## Author

Isaiah Alcayde

University of California, Riverside

CS/EE 147 - GPU Programming

Spring 2026
