#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../include/stb/stb_image.h"
#include "../include/stb/stb_image_write.h"

#include <stdio.h>
#include <stdlib.h>
#include "filters.h"


int main (int argc, char *argv[])
{
    // GPU timing using CUDA events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float gpu_ms;

    // initialize host variables
    // load image
    

    printf("\nLoading image...\n");
    int width;
    int height;
    int channels;
    uint8_t* host_image_in = stbi_load(argv[1], &width, &height, &channels, 1);

    if (!host_image_in) {
        printf("Error: could not load image\n");
        return 1;
    }
    
    printf("Loaded: %d x %d\n", width, height);

    // allocate device variables

    printf("Allocating device variables..."); fflush(stdout);
    printf("\n");
    uint8_t *A_in, *A_out_gaussian, *A_out_sharpen, *A_out_edge; // pointer for host 

    size_t size = width*height;   // size

    int n_pixels = width * height; // for histogram

    cudaMalloc((void**) &A_in, size);
    cudaMalloc((void**) &A_out_gaussian, size);
    cudaMalloc((void**) &A_out_sharpen, size);
    cudaMalloc((void**) &A_out_edge, size);

    int* d_hist;
    cudaMalloc((void**) &d_hist, 256 * sizeof(int));
    cudaMemset(d_hist, 0, 256 * sizeof(int)); // zero out histo

    // output buffer for equalized image
    uint8_t* A_out_histogram;
    cudaMalloc((void**)&A_out_histogram, size);

    cudaDeviceSynchronize();

    // copy image from CPU to GPU
    printf("Copying data from host to device..."); fflush(stdout);
    printf("\n");

    cudaMemcpy(A_in, host_image_in, size, cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();

    // launching kernel ----------------------------------------
    printf("Launching kernels..."); fflush(stdout);
    printf("\n");

    printf("Launching Gaussian kernel..."); fflush(stdout);
    printf("\n");
    // call Gaussian. function from filters.cu on this line
    cudaEventRecord(start);
    launchGaussian(A_in, A_out_gaussian, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gpu_ms, start, stop);

    // CPU version
    double cpu_gaussian_ms = cpu_gaussian_opencv(argv[1]);
    printf("[Gaussian Blur]\n");
    printf("  GPU: %.4f ms\n", gpu_ms);
    printf("  CPU: %.4f ms\n", cpu_gaussian_ms);
    printf("  Speedup: %.2fx\n", cpu_gaussian_ms / gpu_ms);

    
    // pass gaussian blur image to histogram, noise is already removed
    // histogram. reflects true brightness distribution
    printf("Building histogram..."); fflush(stdout);
    printf("\n");
    cudaEventRecord(start);
    launchHistogram(A_out_gaussian, d_hist, n_pixels);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gpu_ms, start, stop);

    // cpu version
    double cpu_histogram_ms = cpu_histogram_opencv(argv[1]);
    printf("[Histogram Equalization]\n");
    printf("  GPU: %.4f ms\n", gpu_ms);
    printf("  CPU: %.4f ms\n", cpu_histogram_ms);
    printf("  Speedup: %.2fx\n", cpu_histogram_ms / gpu_ms);
    // d_hist is GPU array of 256 integers

    // copy histogram to CPU
    // copy array back to CPU array
    int h_hist[256];
    cudaMemcpy(h_hist, d_hist, 256 * sizeof(int), cudaMemcpyDeviceToHost);

    // compute Cumulative Distribution Function running total
    int cdf[256];
    cdf[0] = h_hist[0];
    for(int i = 1; i < 256; i++){
        cdf[i] = cdf[i-1] + h_hist[i];
    }


    // tells us how many pixels have brighness less than or equal to the minimum
    // find first nonzero CDF value
    int cdf_min = 0;
    for(int i = 0; i < 256; i++){
        if(cdf[i] > 0){
            cdf_min = cdf[i];
            break;
        }
    }

    // build lookup table
    // for every possible brightness value 0-255, compute what new brightness should be
    uint8_t h_lut[256];
    for(int i = 0; i < 256; i++){
        h_lut[i] = (uint8_t)(((float)(cdf[i] - cdf_min) / (float)(n_pixels - cdf_min)) * 255.0f);
        // detail that was hidden in dark range becomes visible
    }

    // upload look up table to GPU
    // upload look up table to GPU so kernel can use it
    uint8_t* d_lut;
    cudaMalloc((void**)&d_lut, 256);
    cudaMemcpy(d_lut, h_lut, 256, cudaMemcpyHostToDevice);

    printf("Applying Equalization..."); fflush(stdout);
    printf("\n");
    launchEqualization(A_out_gaussian, A_out_histogram, d_lut, n_pixels);

    cudaError_t cuda_ret = cudaDeviceSynchronize();
    if(cuda_ret != cudaSuccess) printf("Unable to launch kernel\n");printf("\n");
    

    // sharpen kernel
    printf("\nLaunching Sharpen kernel...\n"); fflush(stdout);
    cudaEventRecord(start);
    launchSharpen(A_out_histogram, A_out_sharpen, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gpu_ms, start, stop);

    // cpu version
    double cpu_sharpen_ms = cpu_sharpen_opencv(argv[1]);
    printf("[Sharpen]\n");
    printf("  GPU: %.4f ms\n", gpu_ms);
    printf("  CPU: %.4f ms\n", cpu_sharpen_ms);
    printf("  Speedup: %.2fx\n", cpu_sharpen_ms / gpu_ms);

    // edge detect kernel
    printf("\nLaunching Edge Detect kernel...\n"); fflush(stdout);
    cudaEventRecord(start);
    launchEdgeDetect(A_out_sharpen, A_out_edge, width, height);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&gpu_ms, start, stop);

    // cpu version
    double cpu_edge_ms = cpu_edge_opencv(argv[1]);
    printf("[Edge Detection]\n");
    printf("  GPU: %.4f ms\n", gpu_ms);
    printf("  CPU: %.4f ms\n", cpu_edge_ms);
    printf("  Speedup: %.2fx\n", cpu_edge_ms / gpu_ms);

    
    cuda_ret = cudaDeviceSynchronize();

    // Copy device variables to host and save------------------------------------------
    printf("Copying data from device to host..."); fflush(stdout);
    printf("\n");
    uint8_t* host_gaussian = (uint8_t*)malloc(size);
    uint8_t* host_histogram = (uint8_t*)malloc(size);
    uint8_t* host_sharpen = (uint8_t*)malloc(size);
    uint8_t* host_edge = (uint8_t*)malloc(size);


    // Save results
    cudaMemcpy(host_gaussian, A_out_gaussian, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_histogram, A_out_histogram, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_sharpen, A_out_sharpen, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_edge, A_out_edge, size, cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    stbi_write_png("output/gaussian.png",   width, height, 1, host_gaussian,  width);
    printf("Saved output/gaussian.png\n");
    printf("\n");

    stbi_write_png("output/histogram.png",  width, height, 1, host_histogram, width);
    printf("Saved output/histogram.png\n");
    printf("\n");

    stbi_write_png("output/sharpen.png", width, height, 1, host_sharpen, width);
    printf("Saved output/sharpen.png\n");
    printf("\n");

    stbi_write_png("output/edge.png", width, height, 1, host_edge, width);
    printf("Saved output/edge.png\n");
    printf("\n");
    
    // ── Combined preview image ────────────────────────────────────────────────
    // gaussian(top-left) | histogram(top-right)
    // sharpen(bottom-left) | edge(bottom-right)
    int combined_width  = width * 2;
    int combined_height = height * 2;
    uint8_t* combined = (uint8_t*)calloc(combined_width * combined_height, 1);

    for(int y = 0; y < height; y++){
        for(int x = 0; x < width; x++){
            int src = y * width + x;
            combined[y * combined_width + x]                      = host_gaussian[src];
            combined[y * combined_width + (x + width)]            = host_histogram[src];
            combined[(y + height) * combined_width + x]           = host_sharpen[src];
            combined[(y + height) * combined_width + (x + width)] = host_edge[src];
        }
    }
    stbi_write_png("output/preview.png", combined_width, combined_height, 1, combined, combined_width);
    printf("Saved output/preview.png\n");
    free(combined);

    // free memory
    stbi_image_free(host_image_in);
    free(host_gaussian);
    free(host_histogram);
    free(host_sharpen);
    free(host_edge);
    cudaFree(A_in);
    cudaFree(A_out_gaussian);
    cudaFree(A_out_histogram);
    cudaFree(A_out_sharpen);
    cudaFree(A_out_edge);
    cudaFree(d_lut);
    cudaFree(d_hist);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}