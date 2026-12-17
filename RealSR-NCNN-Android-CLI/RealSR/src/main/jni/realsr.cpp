// realsr implemented with ncnn library
// Optimized with batched Vulkan command submission (reduced GPU waits),
// fine-grained balanced tile sizing, CPU/GPU row overlap, PipelineCache, and allocator reuse.

#include "realsr.h"
#include "hardware_utils.hpp"

#include <algorithm>
#include <fstream>
#include <future>
#include <vector>

#include "realsr_preproc.comp.hex.h"
#include "realsr_postproc.comp.hex.h"
#include "realsr_preproc_tta.comp.hex.h"
#include "realsr_postproc_tta.comp.hex.h"

namespace {

bool detect_int8_param_file(const std::string& parampath)
{
    std::ifstream ifs(parampath);
    if (!ifs.is_open()) return false;
    std::string line;
    int lines_checked = 0;
    while (std::getline(ifs, line) && lines_checked < 512)
    {
        if (line.find("int8_scale_term") != std::string::npos ||
            line.find(" 8=1") != std::string::npos)
        {
            if (line.find("Convolution") != std::string::npos && line.find(" 8=1") != std::string::npos)
                return true;
            if (line.find("int8_scale_term") != std::string::npos)
                return true;
        }
        ++lines_checked;
    }
    return false;
}

ncnn::Mat prepare_row_input_mat(const unsigned char* pixeldata, int w, int channels,
                                int in_tile_y0, int in_tile_y1,
                                int tile_size_y, int prepadding,
                                bool use_fp16_int8_fastpath)
{
    ncnn::Mat in;
    const int safe_tile_h = in_tile_y1 - in_tile_y0;
    if (use_fp16_int8_fastpath)
    {
        const bool is_standard_size = (safe_tile_h == tile_size_y + 2 * prepadding);
        if (is_standard_size)
        {
            in = ncnn::Mat(w, safe_tile_h, (unsigned char*)pixeldata + (size_t)in_tile_y0 * w * channels, (size_t)channels, 1);
        }
        else
        {
            in.create(w, safe_tile_h, (size_t)channels, 1);
            const unsigned char* src = pixeldata + (size_t)in_tile_y0 * w * channels;
            memcpy(in.data, src, (size_t)w * safe_tile_h * channels);
        }
    }
    else
    {
        if (channels == 3)
        {
#if _WIN32
            in = ncnn::Mat::from_pixels(pixeldata + (size_t)in_tile_y0 * w * channels, ncnn::Mat::PIXEL_BGR2RGB, w, safe_tile_h);
#else
            in = ncnn::Mat::from_pixels(pixeldata + (size_t)in_tile_y0 * w * channels, ncnn::Mat::PIXEL_RGB, w, safe_tile_h);
#endif
        }
        else if (channels == 4)
        {
#if _WIN32
            in = ncnn::Mat::from_pixels(pixeldata + (size_t)in_tile_y0 * w * channels, ncnn::Mat::PIXEL_BGRA2RGBA, w, safe_tile_h);
#else
            in = ncnn::Mat::from_pixels(pixeldata + (size_t)in_tile_y0 * w * channels, ncnn::Mat::PIXEL_RGBA, w, safe_tile_h);
#endif
        }
    }
    return in;
}

} // namespace

RealSR::RealSR(int gpuid, bool _tta_mode, int num_threads)
{
    vkdev = gpuid == -1 ? 0 : ncnn::get_gpu_device(gpuid);

    net.opt.num_threads = num_threads;

    pipeline_cache = 0;
    realsr_preproc = 0;
    realsr_postproc = 0;
    bicubic_2x = 0;
    bicubic_3x = 0;
    bicubic_4x = 0;
    tta_mode = _tta_mode;
}

RealSR::~RealSR()
{
    if (vkdev)
    {
        if (cached_blob_vkallocator)
        {
            vkdev->reclaim_blob_allocator(cached_blob_vkallocator);
            cached_blob_vkallocator = nullptr;
        }
        if (cached_staging_vkallocator)
        {
            vkdev->reclaim_staging_allocator(cached_staging_vkallocator);
            cached_staging_vkallocator = nullptr;
        }
    }

    // cleanup preprocess and postprocess pipeline
    {
        delete realsr_preproc;
        delete realsr_postproc;
    }

    if (bicubic_2x)
    {
        bicubic_2x->destroy_pipeline(net.opt);
        delete bicubic_2x;
    }
    if (bicubic_3x)
    {
        bicubic_3x->destroy_pipeline(net.opt);
        delete bicubic_3x;
    }
    if (bicubic_4x)
    {
        bicubic_4x->destroy_pipeline(net.opt);
        delete bicubic_4x;
    }

    net.clear();
    delete pipeline_cache;
    pipeline_cache = nullptr;
}

#if _WIN32
int RealSR::load(const std::wstring& parampath, const std::wstring& modelpath)
#else
int RealSR::load(const std::string& parampath, const std::string& modelpath)
#endif
{
    net.opt.use_vulkan_compute = vkdev != nullptr;
    net.opt.use_fp16_packed = true;
    net.opt.use_fp16_storage = true;
    net.opt.use_fp16_arithmetic = true;
    net.opt.use_int8_storage = true;
    net.opt.use_winograd_convolution = true;
    net.opt.use_sgemm_convolution = true;
    net.opt.use_packing_layout = true;
    net.opt.use_local_pool_allocator = true;

#ifndef _WIN32
    const bool is_int8_model = detect_int8_param_file(parampath);
#else
    const bool is_int8_model = false;
#endif
    if (is_int8_model)
    {
        net.opt.use_int8_packed = true;
        net.opt.use_int8_arithmetic = true;
        net.opt.use_int8_inference = true;
        fprintf(stderr, "Detected INT8 quantized model, enabling INT8 arithmetic.\n");
    }
    else
    {
        net.opt.use_int8_arithmetic = false;
    }

    if (vkdev)
    {
        // Enable modern Vulkan compute optimizations supported by Adreno 7xx/8xx & Mali
        net.opt.use_subgroup_ops = true;
        net.opt.use_shader_local_memory = true;
        net.opt.use_cooperative_matrix = false; // Adreno 840 Vulkan driver returns VK_ERROR_UNKNOWN (-13) on CM shaders

        if (!pipeline_cache)
        {
            pipeline_cache = new ncnn::PipelineCache(vkdev);
        }
        net.opt.pipeline_cache = pipeline_cache;
        net.set_vulkan_device(vkdev);

        if (!cached_blob_vkallocator)
            cached_blob_vkallocator = vkdev->acquire_blob_allocator();
        if (!cached_staging_vkallocator)
            cached_staging_vkallocator = vkdev->acquire_staging_allocator();
    }

#if _WIN32
    {
        FILE* fp = _wfopen(parampath.c_str(), L"rb");
        if (!fp)
        {
            fwprintf(stderr, L"_wfopen %ls failed\n", parampath.c_str());
            return -1;
        }

        net.load_param(fp);

        fclose(fp);
    }
    {
        FILE* fp = _wfopen(modelpath.c_str(), L"rb");
        if (!fp)
        {
            fwprintf(stderr, L"_wfopen %ls failed\n", modelpath.c_str());
            return -1;
        }

        net.load_model(fp);

        fclose(fp);
    }
#else
    if (net.load_param(parampath.c_str()) != 0)
    {
        fprintf(stderr, "load_param %s failed\n", parampath.c_str());
        return -1;
    }
    if (net.load_model(modelpath.c_str()) != 0)
    {
        fprintf(stderr, "load_model %s failed\n", modelpath.c_str());
        return -1;
    }
#endif

    // 获取输入和输出名称
    const auto& input_names = net.input_names();
    const auto& output_names = net.output_names();

    if (input_names.empty()) {
        fprintf(stderr, "model not have input_names\n");
        return -1;
    }
    if (output_names.empty()) {
        fprintf(stderr, "model not have output_names\n");
        return -1;
    }

    // 检查输入名称是否存在
    if (std::find(input_names.begin(), input_names.end(), net_input_name) == input_names.end()) {
        fprintf(stderr, "net_input_name %s -> %s\n", net_input_name.c_str(), input_names[0]);
        net_input_name = input_names[0];
    }

    // 检查输出名称是否存在
    if (std::find(output_names.begin(), output_names.end(), net_output_name) == output_names.end()) {
        fprintf(stderr, "net_output_name %s -> %s\n", net_output_name.c_str(), output_names[0]);
        net_output_name = output_names[0];
    }

    // initialize preprocess and postprocess pipeline
    if (vkdev)
    {
        std::vector<ncnn::vk_specialization_type> specializations(1);
#if _WIN32
        specializations[0].i = 1;
#else
        specializations[0].i = 0;
#endif

        {
            static std::vector<uint32_t> spirv_normal;
            static std::vector<uint32_t> spirv_tta;
            static ncnn::Mutex lock;
            std::vector<uint32_t>& spirv = tta_mode ? spirv_tta : spirv_normal;
            {
                ncnn::MutexLockGuard guard(lock);
                if (spirv.empty())
                {
                    if (tta_mode)
                        compile_spirv_module(realsr_preproc_tta_comp_data, sizeof(realsr_preproc_tta_comp_data), net.opt, spirv);
                    else
                        compile_spirv_module(realsr_preproc_comp_data, sizeof(realsr_preproc_comp_data), net.opt, spirv);
                }
            }

            realsr_preproc = new ncnn::Pipeline(vkdev);
            realsr_preproc->set_optimal_local_size_xyz(8, 8, 3);
            realsr_preproc->create(spirv.data(), spirv.size() * 4, specializations);
        }

        {
            static std::vector<uint32_t> spirv_normal;
            static std::vector<uint32_t> spirv_tta;
            static ncnn::Mutex lock;
            std::vector<uint32_t>& spirv = tta_mode ? spirv_tta : spirv_normal;
            {
                ncnn::MutexLockGuard guard(lock);
                if (spirv.empty())
                {
                    if (tta_mode)
                        compile_spirv_module(realsr_postproc_tta_comp_data, sizeof(realsr_postproc_tta_comp_data), net.opt, spirv);
                    else
                        compile_spirv_module(realsr_postproc_comp_data, sizeof(realsr_postproc_comp_data), net.opt, spirv);
                }
            }

            realsr_postproc = new ncnn::Pipeline(vkdev);
            realsr_postproc->set_optimal_local_size_xyz(8, 8, 3);
            realsr_postproc->create(spirv.data(), spirv.size() * 4, specializations);
        }
    }

    // bicubic 2x/3x/4x for alpha channel
    {
        bicubic_2x = ncnn::create_layer("Interp");
        bicubic_2x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3); // bicubic
        pd.set(1, 2.f);
        pd.set(2, 2.f);
        bicubic_2x->load_param(pd);
        bicubic_2x->create_pipeline(net.opt);
    }
    {
        bicubic_3x = ncnn::create_layer("Interp");
        bicubic_3x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3); // bicubic
        pd.set(1, 3.f);
        pd.set(2, 3.f);
        bicubic_3x->load_param(pd);
        bicubic_3x->create_pipeline(net.opt);
    }
    {
        bicubic_4x = ncnn::create_layer("Interp");
        bicubic_4x->vkdev = vkdev;

        ncnn::ParamDict pd;
        pd.set(0, 3); // bicubic
        pd.set(1, 4.f);
        pd.set(2, 4.f);
        bicubic_4x->load_param(pd);
        bicubic_4x->create_pipeline(net.opt);
    }

    return 0;
}

int RealSR::process(const ncnn::Mat& inimage, ncnn::Mat& outimage) const
{
    if (!vkdev)
    {
        // cpu only
        return process_cpu(inimage, outimage);
    }

    const unsigned char* pixeldata = (const unsigned char*)inimage.data;
    const int w = inimage.w;
    const int h = inimage.h;
    const int channels = inimage.elempack;

    int TILE_SIZE_X = tilesize;
    int TILE_SIZE_Y = tilesize;
    realsr_hw::compute_balanced_tile_xy(w, h, tilesize, auto_tilesize, TILE_SIZE_X, TILE_SIZE_Y);

    // Reuse persistent Vulkan allocators when available to avoid per-image pool churn
    bool borrowed_cached_alloc = false;
    bool expected = false;
    if (cached_blob_vkallocator && cached_staging_vkallocator &&
        allocator_in_use.compare_exchange_strong(expected, true, std::memory_order_acquire))
    {
        borrowed_cached_alloc = true;
    }

    ncnn::VkAllocator* blob_vkallocator = borrowed_cached_alloc ? cached_blob_vkallocator : vkdev->acquire_blob_allocator();
    ncnn::VkAllocator* staging_vkallocator = borrowed_cached_alloc ? cached_staging_vkallocator : vkdev->acquire_staging_allocator();

    ncnn::Option opt = net.opt;
    opt.blob_vkallocator = blob_vkallocator;
    opt.workspace_vkallocator = blob_vkallocator;
    opt.staging_vkallocator = staging_vkallocator;

    const int xtiles = (w + TILE_SIZE_X - 1) / TILE_SIZE_X;
    const int ytiles = (h + TILE_SIZE_Y - 1) / TILE_SIZE_Y;

    const bool use_fp16_int8_fastpath = (opt.use_fp16_storage || opt.use_fp16_packed) && opt.use_int8_storage;
    const size_t in_out_tile_elemsize = (opt.use_fp16_storage || opt.use_fp16_packed) ? 2u : 4u;

    // Adaptive Vulkan command batching: batch multiple xtiles into a single VkCompute
    // submission (combining upload + compute + download) to eliminate redundant GPU waits.
    uint32_t heap_budget = vkdev->get_heap_budget();
    int effective_batch = tile_batch_size;
    if (effective_batch <= 0)
    {
        if (tta_mode || model_size_mb > 15.0)
        {
            // Keep heavy RRDB models at 1 tile per Vulkan submit so each submit stays
            // safely below Android Adreno KGSL ~2s watchdog TDR timeout (VK_ERROR_DEVICE_LOST -4),
            // while still combining upload+compute and compute+download in the same command buffer.
            effective_batch = 1;
        }
        else if (heap_budget >= 4000)
        {
            effective_batch = std::min(xtiles, 4);
        }
        else if (heap_budget >= 1800)
        {
            effective_batch = std::min(xtiles, 2);
        }
        else
        {
            effective_batch = 1;
        }
    }
    effective_batch = std::max(1, std::min(effective_batch, xtiles));

    const int tta_batch = (heap_budget >= 4000) ? 4 : ((heap_budget >= 1800) ? 2 : 1);

    fprintf(stderr, "tile_xy=%dx%d, grid=%dx%d, vk_batch=%d\n",
            TILE_SIZE_X, TILE_SIZE_Y, xtiles, ytiles, effective_batch);

    high_resolution_clock::time_point begin = high_resolution_clock::now();
    high_resolution_clock::time_point time_print_progress = begin;

    // Pre-prepare first row on CPU; subsequent rows are prepared asynchronously
    // while the GPU executes the current row.
    auto make_row_mat = [&](int row_idx) -> ncnn::Mat {
        int y0 = std::max(row_idx * TILE_SIZE_Y - prepadding, 0);
        int y1 = std::min((row_idx + 1) * TILE_SIZE_Y + prepadding, h);
        return prepare_row_input_mat(pixeldata, w, channels, y0, y1, TILE_SIZE_Y, prepadding, use_fp16_int8_fastpath);
    };

    std::future<ncnn::Mat> next_row_future;
    ncnn::Mat current_row_in = (ytiles > 0) ? make_row_mat(0) : ncnn::Mat();

    ncnn::VkCompute cmd(vkdev);

    for (int yi = 0; yi < ytiles; yi++)
    {
        const int tile_h_nopad = std::min((yi + 1) * TILE_SIZE_Y, h) - yi * TILE_SIZE_Y;

        // Overlap next row's CPU strip preparation with current row's GPU execution
        if (yi + 1 < ytiles)
        {
            next_row_future = std::async(std::launch::async, make_row_mat, yi + 1);
        }

        ncnn::Mat in = std::move(current_row_in);

        // Record row upload WITHOUT an immediate submit_and_wait()!
        // Vulkan barriers inside VkCompute synchronize transfer->compute in the same batch.
        ncnn::VkMat in_gpu;
        cmd.record_clone(in, in_gpu, opt);

        int out_tile_y0 = std::max(yi * TILE_SIZE_Y, 0);
        int out_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h);

        ncnn::VkMat out_gpu;
        if (use_fp16_int8_fastpath)
        {
            out_gpu.create(w * scale, (out_tile_y1 - out_tile_y0) * scale, (size_t)channels, 1, blob_vkallocator);
        }
        else
        {
            out_gpu.create(w * scale, (out_tile_y1 - out_tile_y0) * scale, channels, (size_t)4u, 1, blob_vkallocator);
        }

        ncnn::Mat out;
        if (use_fp16_int8_fastpath)
        {
            size_t offset = (size_t)out_tile_y0 * scale * w * scale * channels;
            out = ncnn::Mat(out_gpu.w, out_gpu.h, (unsigned char*)outimage.data + offset, (size_t)channels, 1, opt.blob_allocator);
        }

        for (int batch_start = 0; batch_start < xtiles; batch_start += effective_batch)
        {
            const int batch_end = std::min(batch_start + effective_batch, xtiles);
            const int batch_len = batch_end - batch_start;
            const bool is_last_batch_of_row = (batch_end == xtiles);

            if (tta_mode)
            {
                for (int xi = batch_start; xi < batch_end; xi++)
                {
                    const int tile_w_nopad = std::min((xi + 1) * TILE_SIZE_X, w) - xi * TILE_SIZE_X;

                    // preproc
                    ncnn::VkMat in_tile_gpu[8];
                    ncnn::VkMat in_alpha_tile_gpu;
                    {
                        int tile_x0 = xi * TILE_SIZE_X - prepadding;
                        int tile_x1 = std::min((xi + 1) * TILE_SIZE_X, w) + prepadding;
                        int tile_y0 = yi * TILE_SIZE_Y - prepadding;
                        int tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h) + prepadding;

                        for (int t = 0; t < 4; t++)
                            in_tile_gpu[t].create(tile_x1 - tile_x0, tile_y1 - tile_y0, 3, in_out_tile_elemsize, 1, blob_vkallocator);
                        for (int t = 4; t < 8; t++)
                            in_tile_gpu[t].create(tile_y1 - tile_y0, tile_x1 - tile_x0, 3, in_out_tile_elemsize, 1, blob_vkallocator);

                        if (channels == 4)
                        {
                            in_alpha_tile_gpu.create(tile_w_nopad, tile_h_nopad, 1, in_out_tile_elemsize, 1, blob_vkallocator);
                        }

                        std::vector<ncnn::VkMat> bindings(10);
                        bindings[0] = in_gpu;
                        for (int t = 0; t < 8; t++) bindings[1 + t] = in_tile_gpu[t];
                        bindings[9] = in_alpha_tile_gpu;

                        std::vector<ncnn::vk_constant_type> constants(13);
                        constants[0].i = in_gpu.w;
                        constants[1].i = in_gpu.h;
                        constants[2].i = in_gpu.cstep;
                        constants[3].i = in_tile_gpu[0].w;
                        constants[4].i = in_tile_gpu[0].h;
                        constants[5].i = in_tile_gpu[0].cstep;
                        constants[6].i = prepadding;
                        constants[7].i = prepadding;
                        constants[8].i = xi * TILE_SIZE_X;
                        constants[9].i = std::min(yi * TILE_SIZE_Y, prepadding);
                        constants[10].i = channels;
                        constants[11].i = in_alpha_tile_gpu.w;
                        constants[12].i = in_alpha_tile_gpu.h;

                        ncnn::VkMat dispatcher;
                        dispatcher.w = in_tile_gpu[0].w;
                        dispatcher.h = in_tile_gpu[0].h;
                        dispatcher.c = channels;

                        cmd.record_pipeline(realsr_preproc, bindings, constants, dispatcher);
                    }

                    // Batched TTA inference (reduces 8 serial waits down to 2 or 1)
                    ncnn::VkMat out_tile_gpu[8];
                    for (int ti = 0; ti < 8; ti++)
                    {
                        ncnn::Extractor ex = net.create_extractor();
                        ex.set_blob_vkallocator(blob_vkallocator);
                        ex.set_workspace_vkallocator(blob_vkallocator);
                        ex.set_staging_vkallocator(staging_vkallocator);

                        ex.input(net_input_name.c_str(), in_tile_gpu[ti]);
                        ex.extract(net_output_name.c_str(), out_tile_gpu[ti], cmd);

                        if (((ti + 1) % tta_batch == 0) && (ti + 1 < 8))
                        {
                            cmd.submit_and_wait();
                            cmd.reset();
                        }
                    }

                    ncnn::VkMat out_alpha_tile_gpu;
                    if (channels == 4)
                    {
                        if (scale == 1)      out_alpha_tile_gpu = in_alpha_tile_gpu;
                        else if (scale == 2) bicubic_2x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                        else if (scale == 3) bicubic_3x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                        else if (scale == 4) bicubic_4x->forward(in_alpha_tile_gpu, out_alpha_tile_gpu, cmd, opt);
                    }

                    // postproc
                    {
                        std::vector<ncnn::VkMat> bindings(10);
                        for (int t = 0; t < 8; t++) bindings[t] = out_tile_gpu[t];
                        bindings[8] = out_alpha_tile_gpu;
                        bindings[9] = out_gpu;

                        std::vector<ncnn::vk_constant_type> constants(13);
                        constants[0].i = out_tile_gpu[0].w;
                        constants[1].i = out_tile_gpu[0].h;
                        constants[2].i = out_tile_gpu[0].cstep;
                        constants[3].i = out_gpu.w;
                        constants[4].i = out_gpu.h;
                        constants[5].i = out_gpu.cstep;
                        constants[6].i = xi * TILE_SIZE_X * scale;
                        constants[7].i = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);
                        constants[8].i = prepadding * scale;
                        constants[9].i = prepadding * scale;
                        constants[10].i = channels;
                        constants[11].i = out_alpha_tile_gpu.w;
                        constants[12].i = out_alpha_tile_gpu.h;

                        ncnn::VkMat dispatcher;
                        dispatcher.w = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);
                        dispatcher.h = out_gpu.h;
                        dispatcher.c = channels;

                        cmd.record_pipeline(realsr_postproc, bindings, constants, dispatcher);
                    }

                    if (is_last_batch_of_row && xi + 1 == batch_end)
                    {
                        cmd.record_clone(out_gpu, out, opt);
                    }
                    cmd.submit_and_wait();
                    cmd.reset();
                }
            }
            else
            {
                // Keep all tile VkMats alive for the entire batch until submit_and_wait() completes
                std::vector<ncnn::VkMat> in_tiles(batch_len);
                std::vector<ncnn::VkMat> out_tiles(batch_len);
                std::vector<ncnn::VkMat> in_alpha_tiles(batch_len);
                std::vector<ncnn::VkMat> out_alpha_tiles(batch_len);

                for (int bi = 0; bi < batch_len; bi++)
                {
                    const int xi = batch_start + bi;
                    const int tile_w_nopad = std::min((xi + 1) * TILE_SIZE_X, w) - xi * TILE_SIZE_X;

                    // preproc
                    {
                        int tile_x0 = xi * TILE_SIZE_X - prepadding;
                        int tile_x1 = std::min((xi + 1) * TILE_SIZE_X, w) + prepadding;
                        int tile_y0 = yi * TILE_SIZE_Y - prepadding;
                        int tile_y1 = std::min((yi + 1) * TILE_SIZE_Y, h) + prepadding;

                        in_tiles[bi].create(tile_x1 - tile_x0, tile_y1 - tile_y0, 3, in_out_tile_elemsize, 1, blob_vkallocator);

                        if (channels == 4)
                        {
                            in_alpha_tiles[bi].create(tile_w_nopad, tile_h_nopad, 1, in_out_tile_elemsize, 1, blob_vkallocator);
                        }

                        std::vector<ncnn::VkMat> bindings(3);
                        bindings[0] = in_gpu;
                        bindings[1] = in_tiles[bi];
                        bindings[2] = in_alpha_tiles[bi];

                        std::vector<ncnn::vk_constant_type> constants(13);
                        constants[0].i = in_gpu.w;
                        constants[1].i = in_gpu.h;
                        constants[2].i = in_gpu.cstep;
                        constants[3].i = in_tiles[bi].w;
                        constants[4].i = in_tiles[bi].h;
                        constants[5].i = in_tiles[bi].cstep;
                        constants[6].i = prepadding;
                        constants[7].i = prepadding;
                        constants[8].i = xi * TILE_SIZE_X;
                        constants[9].i = std::min(yi * TILE_SIZE_Y, prepadding);
                        constants[10].i = channels;
                        constants[11].i = in_alpha_tiles[bi].w;
                        constants[12].i = in_alpha_tiles[bi].h;

                        ncnn::VkMat dispatcher;
                        dispatcher.w = in_tiles[bi].w;
                        dispatcher.h = in_tiles[bi].h;
                        dispatcher.c = channels;

                        cmd.record_pipeline(realsr_preproc, bindings, constants, dispatcher);
                    }

                    // realsr inference
                    {
                        ncnn::Extractor ex = net.create_extractor();
                        ex.set_blob_vkallocator(blob_vkallocator);
                        ex.set_workspace_vkallocator(blob_vkallocator);
                        ex.set_staging_vkallocator(staging_vkallocator);

                        ex.input(net_input_name.c_str(), in_tiles[bi]);
                        ex.extract(net_output_name.c_str(), out_tiles[bi], cmd);
                    }

                    if (channels == 4)
                    {
                        if (scale == 1)      out_alpha_tiles[bi] = in_alpha_tiles[bi];
                        else if (scale == 2) bicubic_2x->forward(in_alpha_tiles[bi], out_alpha_tiles[bi], cmd, opt);
                        else if (scale == 3) bicubic_3x->forward(in_alpha_tiles[bi], out_alpha_tiles[bi], cmd, opt);
                        else if (scale == 4) bicubic_4x->forward(in_alpha_tiles[bi], out_alpha_tiles[bi], cmd, opt);
                    }

                    // postproc
                    {
                        std::vector<ncnn::VkMat> bindings(3);
                        bindings[0] = out_tiles[bi];
                        bindings[1] = out_alpha_tiles[bi];
                        bindings[2] = out_gpu;

                        std::vector<ncnn::vk_constant_type> constants(13);
                        constants[0].i = out_tiles[bi].w;
                        constants[1].i = out_tiles[bi].h;
                        constants[2].i = out_tiles[bi].cstep;
                        constants[3].i = out_gpu.w;
                        constants[4].i = out_gpu.h;
                        constants[5].i = out_gpu.cstep;
                        constants[6].i = xi * TILE_SIZE_X * scale;
                        constants[7].i = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);
                        constants[8].i = prepadding * scale;
                        constants[9].i = prepadding * scale;
                        constants[10].i = channels;
                        constants[11].i = out_alpha_tiles[bi].w;
                        constants[12].i = out_alpha_tiles[bi].h;

                        ncnn::VkMat dispatcher;
                        dispatcher.w = std::min(TILE_SIZE_X * scale, out_gpu.w - xi * TILE_SIZE_X * scale);
                        dispatcher.h = out_gpu.h;
                        dispatcher.c = channels;

                        cmd.record_pipeline(realsr_postproc, bindings, constants, dispatcher);
                    }
                }

                // Append download directly to the last batch of the row (single submit_and_wait!)
                if (is_last_batch_of_row)
                {
                    cmd.record_clone(out_gpu, out, opt);
                }

                cmd.submit_and_wait();
                cmd.reset();
            }

            high_resolution_clock::time_point end = high_resolution_clock::now();
            float time_span_print_progress = duration_cast<duration<double>>(
                    end - time_print_progress).count();
            float progress_tile = (float)(yi * xtiles + batch_end);
            if (time_span_print_progress > 0.3 || (yi + 1 == ytiles && batch_end == xtiles))
            {
                double progress = progress_tile / (ytiles * xtiles);
                double time_span = duration_cast<duration<double>>(end - begin).count();
                fprintf(stderr, "%5.2f%%\t[%5.2fs /%5.2f ETA]\n", progress * 100, time_span,
                        time_span / progress - time_span);
                time_print_progress = end;
            }
        }

        if (!use_fp16_int8_fastpath)
        {
            if (channels == 3)
            {
#if _WIN32
                out.to_pixels((unsigned char*)outimage.data + (size_t)yi * scale * TILE_SIZE_Y * w * scale * channels, ncnn::Mat::PIXEL_RGB2BGR);
#else
                out.to_pixels((unsigned char*)outimage.data + (size_t)yi * scale * TILE_SIZE_Y * w * scale * channels, ncnn::Mat::PIXEL_RGB);
#endif
            }
            if (channels == 4)
            {
#if _WIN32
                out.to_pixels((unsigned char*)outimage.data + (size_t)yi * scale * TILE_SIZE_Y * w * scale * channels, ncnn::Mat::PIXEL_RGBA2BGRA);
#else
                out.to_pixels((unsigned char*)outimage.data + (size_t)yi * scale * TILE_SIZE_Y * w * scale * channels, ncnn::Mat::PIXEL_RGBA);
#endif
            }
        }

        if (yi + 1 < ytiles)
        {
            current_row_in = next_row_future.get();
        }
    }

    if (borrowed_cached_alloc)
    {
        allocator_in_use.store(false, std::memory_order_release);
    }
    else
    {
        vkdev->reclaim_blob_allocator(blob_vkallocator);
        vkdev->reclaim_staging_allocator(staging_vkallocator);
    }

    return 0;
}

int RealSR::process_cpu(const ncnn::Mat& inimage, ncnn::Mat& outimage) const
{
    const unsigned char* pixeldata = (const unsigned char*)inimage.data;
    const int w = inimage.w;
    const int h = inimage.h;
    const int channels = inimage.elempack;

    int TILE_SIZE_X = tilesize;
    int TILE_SIZE_Y = tilesize;
    realsr_hw::compute_balanced_tile_xy(w, h, tilesize, auto_tilesize, TILE_SIZE_X, TILE_SIZE_Y);

    ncnn::Option opt = net.opt;

    const int xtiles = (w + TILE_SIZE_X - 1) / TILE_SIZE_X;
    const int ytiles = (h + TILE_SIZE_Y - 1) / TILE_SIZE_Y;

    high_resolution_clock::time_point begin = high_resolution_clock::now();
    high_resolution_clock::time_point time_print_progress = begin;

    for (int yi = 0; yi < ytiles; yi++)
    {
        const int tile_h_nopad = std::min((yi + 1) * TILE_SIZE_Y, h) - yi * TILE_SIZE_Y;

        int in_tile_y0 = std::max(yi * TILE_SIZE_Y - prepadding, 0);
        int in_tile_y1 = std::min((yi + 1) * TILE_SIZE_Y + prepadding, h);

        for (int xi = 0; xi < xtiles; xi++)
        {
            const int tile_w_nopad = std::min((xi + 1) * TILE_SIZE_X, w) - xi * TILE_SIZE_X;

            int in_tile_x0 = std::max(xi * TILE_SIZE_X - prepadding, 0);
            int in_tile_x1 = std::min((xi + 1) * TILE_SIZE_X + prepadding, w);

            // crop tile
            ncnn::Mat in;
            {
                if (channels == 3)
                {
#if _WIN32
                    in = ncnn::Mat::from_pixels_roi(pixeldata, ncnn::Mat::PIXEL_BGR2RGB, w, h, in_tile_x0, in_tile_y0, in_tile_x1 - in_tile_x0, in_tile_y1 - in_tile_y0);
#else
                    in = ncnn::Mat::from_pixels_roi(pixeldata, ncnn::Mat::PIXEL_RGB, w, h, in_tile_x0, in_tile_y0, in_tile_x1 - in_tile_x0, in_tile_y1 - in_tile_y0);
#endif
                }
                if (channels == 4)
                {
#if _WIN32
                    in = ncnn::Mat::from_pixels_roi(pixeldata, ncnn::Mat::PIXEL_BGRA2RGBA, w, h, in_tile_x0, in_tile_y0, in_tile_x1 - in_tile_x0, in_tile_y1 - in_tile_y0);
#else
                    in = ncnn::Mat::from_pixels_roi(pixeldata, ncnn::Mat::PIXEL_RGBA, w, h, in_tile_x0, in_tile_y0, in_tile_x1 - in_tile_x0, in_tile_y1 - in_tile_y0);
#endif
                }
            }

            ncnn::Mat out;

            if (tta_mode)
            {
                ncnn::Mat in_tile[8];
                ncnn::Mat in_alpha_tile, in_alpah_tile_nocrop;
                {
                    in_tile[0].create(in.w, in.h, 3);
                    for (int q = 0; q < 3; q++)
                    {
                        const float* ptr = in.channel(q);
                        float* outptr0 = in_tile[0].channel(q);

                        for (int i = 0; i < in.h; i++)
                        {
                            for (int j = 0; j < in.w; j++)
                            {
                                *outptr0++ = *ptr++ * (1 / 255.f);
                            }
                        }
                    }

                    if (channels == 4)
                    {
                        in_alpah_tile_nocrop = in.channel_range(3, 1).clone();
                        int crop_top = (yi * TILE_SIZE_Y - in_tile_y0);
                        int crop_bottom = in_tile_y1 - std::min(yi * TILE_SIZE_Y + TILE_SIZE_Y, h);
                        int crop_left = (xi * TILE_SIZE_X - in_tile_x0);
                        int crop_right = in_tile_x1 - std::min(xi * TILE_SIZE_X + TILE_SIZE_X, w);
                        ncnn::copy_cut_border(in_alpah_tile_nocrop, in_alpha_tile, crop_top, crop_bottom, crop_left, crop_right);
                    }
                }

                {
                    int pad_top = std::max(prepadding - yi * TILE_SIZE_Y, 0);
                    int pad_bottom = std::max(std::min((yi + 1) * TILE_SIZE_Y + prepadding - h, prepadding), 0);
                    int pad_left = std::max(prepadding - xi * TILE_SIZE_X, 0);
                    int pad_right = std::max(std::min((xi + 1) * TILE_SIZE_X + prepadding - w, prepadding), 0);

                    ncnn::Mat in_tile_padded;
                    ncnn::copy_make_border(in_tile[0], in_tile_padded, pad_top, pad_bottom, pad_left, pad_right, 2, 0.f, net.opt);
                    in_tile[0] = in_tile_padded;
                }

                {
                    in_tile[1].create(in_tile[0].w, in_tile[0].h, 3);
                    in_tile[2].create(in_tile[0].w, in_tile[0].h, 3);
                    in_tile[3].create(in_tile[0].w, in_tile[0].h, 3);
                    in_tile[4].create(in_tile[0].h, in_tile[0].w, 3);
                    in_tile[5].create(in_tile[0].h, in_tile[0].w, 3);
                    in_tile[6].create(in_tile[0].h, in_tile[0].w, 3);
                    in_tile[7].create(in_tile[0].h, in_tile[0].w, 3);

                    for (int q = 0; q < 3; q++)
                    {
                        const ncnn::Mat in_tile_0 = in_tile[0].channel(q);
                        ncnn::Mat in_tile_1 = in_tile[1].channel(q);
                        ncnn::Mat in_tile_2 = in_tile[2].channel(q);
                        ncnn::Mat in_tile_3 = in_tile[3].channel(q);
                        ncnn::Mat in_tile_4 = in_tile[4].channel(q);
                        ncnn::Mat in_tile_5 = in_tile[5].channel(q);
                        ncnn::Mat in_tile_6 = in_tile[6].channel(q);
                        ncnn::Mat in_tile_7 = in_tile[7].channel(q);

                        for (int i = 0; i < in_tile[0].h; i++)
                        {
                            const float* outptr0 = in_tile_0.row(i);
                            float* outptr1 = in_tile_1.row(in_tile[0].h - 1 - i);
                            float* outptr2 = in_tile_2.row(i) + in_tile[0].w - 1;
                            float* outptr3 = in_tile_3.row(in_tile[0].h - 1 - i) + in_tile[0].w - 1;

                            for (int j = 0; j < in_tile[0].w; j++)
                            {
                                float* outptr4 = in_tile_4.row(j) + i;
                                float* outptr5 = in_tile_5.row(in_tile[0].w - 1 - j) + i;
                                float* outptr6 = in_tile_6.row(j) + in_tile[0].h - 1 - i;
                                float* outptr7 = in_tile_7.row(in_tile[0].w - 1 - j) + in_tile[0].h - 1 - i;

                                float v = *outptr0++;
                                *outptr1++ = v;
                                *outptr2-- = v;
                                *outptr3-- = v;
                                *outptr4 = v;
                                *outptr5 = v;
                                *outptr6 = v;
                                *outptr7 = v;
                            }
                        }
                    }
                }

                ncnn::Mat out_tile[8];
                for (int ti = 0; ti < 8; ti++)
                {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input(net_input_name.c_str(), in_tile[ti]);
                    ex.extract(net_output_name.c_str(), out_tile[ti]);
                }

                ncnn::Mat out_alpha_tile;
                if (channels == 4)
                {
                    if (scale == 1)      out_alpha_tile = in_alpha_tile;
                    else if (scale == 2) bicubic_2x->forward(in_alpha_tile, out_alpha_tile, opt);
                    else if (scale == 3) bicubic_3x->forward(in_alpha_tile, out_alpha_tile, opt);
                    else if (scale == 4) bicubic_4x->forward(in_alpha_tile, out_alpha_tile, opt);
                }

                {
                    out.create(tile_w_nopad * scale, tile_h_nopad * scale, channels);
                    for (int q = 0; q < 3; q++)
                    {
                        const ncnn::Mat out_tile_0 = out_tile[0].channel(q);
                        const ncnn::Mat out_tile_1 = out_tile[1].channel(q);
                        const ncnn::Mat out_tile_2 = out_tile[2].channel(q);
                        const ncnn::Mat out_tile_3 = out_tile[3].channel(q);
                        const ncnn::Mat out_tile_4 = out_tile[4].channel(q);
                        const ncnn::Mat out_tile_5 = out_tile[5].channel(q);
                        const ncnn::Mat out_tile_6 = out_tile[6].channel(q);
                        const ncnn::Mat out_tile_7 = out_tile[7].channel(q);
                        float* outptr = out.channel(q);

                        for (int i = 0; i < out.h; i++)
                        {
                            const float* ptr0 = out_tile_0.row(i + prepadding * scale) + prepadding * scale;
                            const float* ptr1 = out_tile_1.row(out_tile[0].h - 1 - i - prepadding * scale) + prepadding * scale;
                            const float* ptr2 = out_tile_2.row(i + prepadding * scale) + out_tile[0].w - 1 - prepadding * scale;
                            const float* ptr3 = out_tile_3.row(out_tile[0].h - 1 - i - prepadding * scale) + out_tile[0].w - 1 - prepadding * scale;

                            for (int j = 0; j < out.w; j++)
                            {
                                const float* ptr4 = out_tile_4.row(j + prepadding * scale) + i + prepadding * scale;
                                const float* ptr5 = out_tile_5.row(out_tile[0].w - 1 - j - prepadding * scale) + i + prepadding * scale;
                                const float* ptr6 = out_tile_6.row(j + prepadding * scale) + out_tile[0].h - 1 - i - prepadding * scale;
                                const float* ptr7 = out_tile_7.row(out_tile[0].w - 1 - j - prepadding * scale) + out_tile[0].h - 1 - i - prepadding * scale;

                                float v = (*ptr0++ + *ptr1++ + *ptr2-- + *ptr3-- + *ptr4 + *ptr5 + *ptr6 + *ptr7) / 8;
                                *outptr++ = v * 255.f + 0.5f;
                            }
                        }
                    }

                    if (channels == 4)
                    {
                        memcpy(out.channel_range(3, 1), out_alpha_tile, out_alpha_tile.total() * sizeof(float));
                    }
                }
            }
            else
            {
                ncnn::Mat in_tile;
                ncnn::Mat in_alpha_tile, in_alpah_tile_nocrop;
                {
                    in_tile.create(in.w, in.h, 3);
                    for (int q = 0; q < 3; q++)
                    {
                        const float* ptr = in.channel(q);
                        float* outptr = in_tile.channel(q);

                        for (int i = 0; i < in.w * in.h; i++)
                        {
                            *outptr++ = *ptr++ * (1 / 255.f);
                        }
                    }

                    if (channels == 4)
                    {
                        in_alpah_tile_nocrop = in.channel_range(3, 1).clone();
                        int crop_top = (yi * TILE_SIZE_Y - in_tile_y0);
                        int crop_bottom = in_tile_y1 - std::min(yi * TILE_SIZE_Y + TILE_SIZE_Y, h);
                        int crop_left = (xi * TILE_SIZE_X - in_tile_x0);
                        int crop_right = in_tile_x1 - std::min(xi * TILE_SIZE_X + TILE_SIZE_X, w);
                        ncnn::copy_cut_border(in_alpah_tile_nocrop, in_alpha_tile, crop_top, crop_bottom, crop_left, crop_right);
                    }
                }

                {
                    int pad_top = std::max(prepadding - yi * TILE_SIZE_Y, 0);
                    int pad_bottom = std::max(std::min((yi + 1) * TILE_SIZE_Y + prepadding - h, prepadding), 0);
                    int pad_left = std::max(prepadding - xi * TILE_SIZE_X, 0);
                    int pad_right = std::max(std::min((xi + 1) * TILE_SIZE_X + prepadding - w, prepadding), 0);

                    ncnn::Mat in_tile_padded;
                    ncnn::copy_make_border(in_tile, in_tile_padded, pad_top, pad_bottom, pad_left, pad_right, 2, 0.f, net.opt);
                    in_tile = in_tile_padded;
                }

                ncnn::Mat out_tile;
                {
                    ncnn::Extractor ex = net.create_extractor();
                    ex.input(net_input_name.c_str(), in_tile);
                    ex.extract(net_output_name.c_str(), out_tile);
                }

                ncnn::Mat out_alpha_tile;
                if (channels == 4)
                {
                    if (scale == 1)      out_alpha_tile = in_alpha_tile;
                    else if (scale == 2) bicubic_2x->forward(in_alpha_tile, out_alpha_tile, opt);
                    else if (scale == 3) bicubic_3x->forward(in_alpha_tile, out_alpha_tile, opt);
                    else if (scale == 4) bicubic_4x->forward(in_alpha_tile, out_alpha_tile, opt);
                }

                {
                    out.create(tile_w_nopad * scale, tile_h_nopad * scale, channels);
                    for (int q = 0; q < 3; q++)
                    {
                        float* outptr = out.channel(q);
                        for (int i = 0; i < out.h; i++)
                        {
                            const float* ptr = out_tile.channel(q).row(i + prepadding * scale) + prepadding * scale;
                            for (int j = 0; j < out.w; j++)
                            {
                                *outptr++ = *ptr++ * 255.f + 0.5f;
                            }
                        }
                    }

                    if (channels == 4)
                    {
                        memcpy(out.channel_range(3, 1), out_alpha_tile, out_alpha_tile.total() * sizeof(float));
                    }
                }
            }

            {
                size_t dst_offset = (size_t)yi * scale * TILE_SIZE_Y * w * scale * channels + (size_t)xi * scale * TILE_SIZE_X * channels;
                if (channels == 3)
                {
#if _WIN32
                    out.to_pixels((unsigned char*)outimage.data + dst_offset, ncnn::Mat::PIXEL_RGB2BGR, w * scale * channels);
#else
                    out.to_pixels((unsigned char*)outimage.data + dst_offset, ncnn::Mat::PIXEL_RGB, w * scale * channels);
#endif
                }
                if (channels == 4)
                {
#if _WIN32
                    out.to_pixels((unsigned char*)outimage.data + dst_offset, ncnn::Mat::PIXEL_RGBA2BGRA, w * scale * channels);
#else
                    out.to_pixels((unsigned char*)outimage.data + dst_offset, ncnn::Mat::PIXEL_RGBA, w * scale * channels);
#endif
                }
            }

            high_resolution_clock::time_point end = high_resolution_clock::now();
            float time_span_print_progress = duration_cast<duration<double>>(
                    end - time_print_progress).count();
            float progress_tile = (float)(yi * xtiles + xi + 1);
            if (time_span_print_progress > 0.5 || (yi + 1 == ytiles && xi + 3 > xtiles))
            {
                double progress = progress_tile / (ytiles * xtiles);
                double time_span = duration_cast<duration<double>>(end - begin).count();
                fprintf(stderr, "%5.2f%%\t[%5.2fs /%5.2f ETA]\n", progress * 100, time_span,
                        time_span / progress - time_span);
                time_print_progress = end;
            }
        }
    }

    return 0;
}
