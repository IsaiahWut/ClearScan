#include <stdio.h>
#include "../include/filters.h"
#include <opencv2/opencv.hpp>
#include <chrono>
using namespace cv;
using namespace std::chrono;

#define BLOCK_SIZE 16
// total threads = total blocks * threads Per Block
// 256 threads per block
// 8 warps
// total threads = 1048576 = 1024 * 1024

// ------------------------------------------
// KERNELS
// ------------------------------------------
/*
every pixel replace it with a weight average of itself and its neighbors
2D thread grid - one thread per pixel

Each thread computes 3x3 convolution using the mask

Neighbor coordinates clamped with min/max to handle the borders of the image (out of bounds)

Block size same for all kernels

use opencv for cpu baseline
use my own pipeline for gpu comparison

*/
__global__ void gaussian(uint8_t* in, uint8_t* out, int width, int height) {
    // gaussian kernel
    float mask[3][3] = {
        {1/16.f, 2/16.f, 1/16.f},
        {2/16.f, 4/16.f, 2/16.f},
        {1/16.f, 2/16.f, 1/16.f}
    };

    int xThread = blockIdx.x * blockDim.x + threadIdx.x;
    int yThread = blockIdx.y * blockDim.y + threadIdx.y;
    if (xThread >= width || yThread >= height) return;  // bounds check

    float sum = 0.0f;

    // convolution for blur
    for(int dy = -1; dy <= 1; dy++){
        for(int dx = -1; dx <= 1; dx++){
            int nx = min(max(xThread + dx, 0), width - 1);
            int ny = min(max(yThread + dy, 0), height - 1);

            int neighbor_index = ny * width + nx;

            // weight of the mask
            float weight = mask[dy + 1][dx + 1];

            sum += weight * in[neighbor_index];
        }
    }
    // output image 
    out[yThread * width + xThread] = (uint8_t) sum;
}

/*
Know distribution of how many pixels are dark and how many are bright

count how many pixels have each brightness value and put them into each bucket
use privitazation from technique , each thread block gets its own private histogram in SM
atomic operations instead of global memory operations
merge private histograms using atomicAdd
*/
__global__ void buildHistogram(uint8_t* in, int* histogram, int n_pixels){
    __shared__ unsigned int histo_private[256]; // 256 bins fixed size

    // initialize bins to 0
    if(threadIdx.x < 256) histo_private[threadIdx.x] = 0;
    __syncthreads();

    // interleaved partitioning from lecture
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    while(i < n_pixels){
        atomicAdd(&histo_private[in[i]], 1); // in[i] is 0-255, this is stride
        i+=stride;
    }
    __syncthreads();
    // merge private copy into global histogram
    if(threadIdx.x < 256){
        atomicAdd(&(histogram[threadIdx.x]), histo_private[threadIdx.x]);
    }
}

/*
    Applying the histogram to the image and change the pixels
    each thread reads one pixel, looks up the new value in the lookup table, writes it to the image
*/
__global__ void applyEqualization(uint8_t* in, uint8_t* out, uint8_t* lut, int n_pixels){
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= n_pixels) return;

    out[idx] = lut[in[idx]]; 
}

/*
Enhance fine detail by amplifying differences between a pixel and its blurred version, make details more defined

Same Mask as gaussian
iterate over the same pixels just like gaussian

do sharpen formula at the end  to isolate fine detail and adding it back to amplify it

extra boundary clamp to prevent overflow
uses the sum to enhance the original image
*/
__global__ void sharpen(uint8_t* in, uint8_t* out, int width, int height){
    float mask[3][3] = {
        {1/16.f, 2/16.f, 1/16.f},
        {2/16.f, 4/16.f, 2/16.f},
        {1/16.f, 2/16.f, 1/16.f}
    };

    int xThread = blockIdx.x * blockDim.x + threadIdx.x;
    int yThread = blockIdx.y * blockDim.y + threadIdx.y;
    if(xThread >= width || yThread >= height) return;

    float sum = 0.0f;
    
    // step 1: compute blurred value just like gaussian
    // get original pixel value
    for(int dy = -1; dy <= 1; dy++){
        for(int dx = -1; dx <= 1; dx++){
            int nx = min(max(xThread + dx, 0), width - 1);
            int ny = min(max(yThread + dy, 0), height - 1);

            int neighbor_index = ny * width + nx;
            float weight = mask[dy + 1][dx + 1];
            sum += weight * in[neighbor_index];
        }
    }

    // sharpen multipler
    // sharpened = original + 4.0 (original - blurred)
    float original = in[yThread * width + xThread];
    float sharpened = original + 4.0f * (original - sum);
    // clamp to 0-255 and write to out
    out[yThread * width + xThread] = (uint8_t)min(max((int)sharpened, 0), 255);
}


/*
calculate how fast pixel values change across the image. 
detect bone edge and brighten it, darken soft tissue on the other. 

fractures will be more apparent now
measures how fast brightness changes at every pixel
bone boundaries are where brightness changes quickly, highlights edges

Same thread initialization, loop over same but with 2 different masks
combine the two sums with sqrtf()

bound the results to prevent boundary edge detection
*/
__global__ void edgeDetect(uint8_t* in, uint8_t* out, int width, int height){
    // thread initializations
    int xThread = blockIdx.x * blockDim.x + threadIdx.x;
    int yThread = blockIdx.y * blockDim.y + threadIdx.y;
    if (xThread >= width || yThread >= height) return;  // bounds check

    // Gx Kernel Weights masks
    // Gy Kernel Weights

    float Xmask[3][3] = {
        {-1.0f, 0.0f, 1.0f},
        {-2.0f, 0.0f, 2.0f},
        {-1.0f, 0.0f, 1.0f}
    };

    float Ymask[3][3] = {
        {-1.0f, -2.0f, -1.0f},
        {0.0f, 0.0f, 0.0f},
        {1.0f, 2.0f, 1.0f}
    };

    float sumX = 0.0f;
    float sumY = 0.0f;

    // same loop structure as previous kernels
    for(int dy = -1; dy <= 1; dy++){
        for(int dx = -1; dx <= 1; dx++){
            int nx = min(max(xThread + dx, 0), width - 1);
            int ny = min(max(yThread + dy, 0), height - 1);

            int neighbor_index = ny * width + nx;
            float edgeX = Xmask[dy + 1][dx + 1];
            sumX += edgeX * in[neighbor_index];

            float edgeY = Ymask[dy + 1][dx + 1];
            sumY += edgeY * in[neighbor_index];
        }
    }

    // magnitude
    float magnitude = sqrtf(sumX * sumX + sumY * sumY);

    // clamp to 0-255 threads and then write to out
    // clamp to prevent out of bounds
    out[yThread * width + xThread] = (uint8_t)min((int)magnitude, 255);
}


// ------------------------------------------
// KERNEL CALLS
// ------------------------------------------
void launchGaussian(uint8_t* d_in, uint8_t* d_out, int width, int height)
{
    // Initialize thread block and kernel grid dimensions ---------------------
    // 16 x 16, during lecture a multiple of 256 was recommended
    dim3 threads(BLOCK_SIZE, BLOCK_SIZE); // defines number of threads in a block, each block has 16x16 group of threads
    dim3 blocks(
        ((width + 16 - 1) / 16), ((height + 16 - 1) / 16)
    ); // defines how many blocks we need in the grid to cover the entire matrix
    gaussian<<<blocks, threads>>>(d_in, d_out, width, height); // tells kernel how many blocks and threads to use in parallel
}


void launchHistogram(uint8_t* d_in, int* d_hist, int n_pixels){
    int threads = 256;
    int blocks = (n_pixels + threads - 1) / threads;
    buildHistogram<<<blocks, threads>>>(d_in, d_hist, n_pixels);
}

void launchEqualization(uint8_t* d_in, uint8_t* d_out, uint8_t* d_lut, int n_pixels){
    int threads = 256;
    int blocks = (n_pixels + threads - 1) / threads;
    applyEqualization<<<blocks, threads>>>(d_in, d_out, d_lut, n_pixels);
}


void launchSharpen(uint8_t* d_in, uint8_t* d_out, int width, int height)
{
    // Initialize thread block and kernel grid dimensions ---------------------
    // 16 x 16, during lecture a multiple of 256 was recommended
    dim3 threads(BLOCK_SIZE, BLOCK_SIZE); // defines number of threads in a block, each block has 16x16 group of threads
    dim3 blocks(
        ((width + 16 - 1) / 16), ((height + 16 - 1) / 16)
    ); // defines how many blocks we need in the grid to cover the entire matrix
    sharpen<<<blocks, threads>>>(d_in, d_out, width, height); // tells kernel how many blocks and threads to use in parallel
}

void launchEdgeDetect(uint8_t* d_in, uint8_t* d_out, int width, int height)
{
    // Initialize thread block and kernel grid dimensions ---------------------
    // 16 x 16, during lecture a multiple of 256 was recommended
    dim3 threads(BLOCK_SIZE, BLOCK_SIZE); // defines number of threads in a block, each block has 16x16 group of threads
    dim3 blocks(
        ((width + 16 - 1) / 16), ((height + 16 - 1) / 16)
    ); // defines how many blocks we need in the grid to cover the entire matrix
    edgeDetect<<<blocks, threads>>>(d_in, d_out, width, height); // tells kernel how many blocks and threads to use in parallel
}

// CPU Baseline Filter Functions:
// call gaussian blur function from opencv
double cpu_gaussian_opencv(const char* filename) {
    Mat img = imread(filename, IMREAD_GRAYSCALE);
    Mat out;
    auto start = high_resolution_clock::now();
    GaussianBlur(img, out, Size(3,3), 0.85);
    auto end = high_resolution_clock::now();
    return duration<double, std::milli>(end - start).count();
}

// call Gaussian blur just like Kernel, but then different weight
double cpu_sharpen_opencv(const char* filename) {
    Mat img = imread(filename, IMREAD_GRAYSCALE);
    Mat blurred, out;
    auto start = high_resolution_clock::now();
    GaussianBlur(img, blurred, Size(3,3), 0.85);
    addWeighted(img, 1.0 + 4.0, blurred, -4.0, 0, out);
    auto end = high_resolution_clock::now();
    return duration<double, std::milli>(end - start).count();
}

// call sobel edge function from opencv
double cpu_edge_opencv(const char* filename) {
    Mat img = imread(filename, IMREAD_GRAYSCALE);
    Mat out;
    auto start = high_resolution_clock::now();
    Sobel(img, out, CV_8U, 1, 1);
    auto end = high_resolution_clock::now();
    return duration<double, std::milli>(end - start).count();
}

//call histogram function 
double cpu_histogram_opencv(const char* filename) {
    Mat img = imread(filename, IMREAD_GRAYSCALE);
    Mat out;
    auto start = high_resolution_clock::now();
    equalizeHist(img, out);
    auto end = high_resolution_clock::now();
    return duration<double, std::milli>(end - start).count();
}