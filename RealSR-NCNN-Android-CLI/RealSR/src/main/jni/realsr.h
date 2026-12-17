// realsr implemented with ncnn library

#ifndef REALSR_H
#define REALSR_H

#include <atomic>
#include <string>

// ncnn
#include "net.h"
#include "gpu.h"
#include "layer.h"
#include "pipelinecache.h"
#include <chrono>

using namespace std::chrono;
class RealSR
{
public:
    RealSR(int gpuid, bool tta_mode = false, int num_threads = 1);
    ~RealSR();

#if _WIN32
    int load(const std::wstring& parampath, const std::wstring& modelpath);
#else
    int load(const std::string& parampath, const std::string& modelpath);
#endif

    int process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const;

    int process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage) const;

public:
    // realsr parameters
    int scale;
    int tilesize;
    int prepadding;
    bool auto_tilesize = false;
    int tile_batch_size = 0; // 0 = auto based on heap_budget and model size
    double model_size_mb = 0.0;
    std::string net_input_name = "data";
    std::string net_output_name = "output";
private:
    ncnn::VulkanDevice* vkdev;
    ncnn::Net net;
    ncnn::PipelineCache* pipeline_cache;
    ncnn::Pipeline* realsr_preproc;
    ncnn::Pipeline* realsr_postproc;
    ncnn::Layer* bicubic_2x;
    ncnn::Layer* bicubic_3x;
    ncnn::Layer* bicubic_4x;
    bool tta_mode;

    // Reusable allocators to reduce Vulkan memory pool acquire/reclaim overhead
    mutable std::atomic<bool> allocator_in_use{false};
    mutable ncnn::VkAllocator* cached_blob_vkallocator = nullptr;
    mutable ncnn::VkAllocator* cached_staging_vkallocator = nullptr;
};

#endif // REALSR_H
