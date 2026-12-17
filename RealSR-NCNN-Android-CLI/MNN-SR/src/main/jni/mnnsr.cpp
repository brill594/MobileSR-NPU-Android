//
// Created by Yazii on 2025/3/16.
//
#include "mnnsr.h"
#include "hardware_utils.hpp"
#include <thread>
#include <mutex>

#include "MNN/ErrorCode.hpp"
#define MNN_USER_SET_DEVICE
#include "MNN/MNNSharedContext.h"
#ifdef __ANDROID__
#include <dlfcn.h>
#include <cstdlib>
#include <climits>
#include <unistd.h>
#include "MNN/MNNQnnBackend.h"
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif


#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <cstdio> // For fprintf

using namespace MNN;

namespace {

#ifdef __ANDROID__
bool ensure_qnn_runtime_registered(const std::string& runtime_dir) {
    static std::once_flag once;
    static bool registered = false;
    std::call_once(once, [&]() {
        // Ensure ADSP_LIBRARY_PATH includes runtime_dir so Hexagon DSP can locate libQnnHtpV*Skel.so
        const char* cur_adsp = getenv("ADSP_LIBRARY_PATH");
        std::string new_adsp = runtime_dir + ";/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp";
        if (cur_adsp && cur_adsp[0] != '\0') {
            new_adsp = runtime_dir + ";" + std::string(cur_adsp);
        }
        setenv("ADSP_LIBRARY_PATH", new_adsp.c_str(), 1);

        std::string plugin_path = runtime_dir + "/libMNN_Backend_QNN.so";
        void* handle = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
        if (!handle) {
            handle = dlopen("libMNN_Backend_QNN.so", RTLD_NOW | RTLD_GLOBAL);
        }
        if (!handle) {
            fprintf(stderr, "[NPU/QNN] Plugin libMNN_Backend_QNN.so not found: %s\n", dlerror());
            return;
        }
        auto reg_fn = reinterpret_cast<MNNQnnStatus (*)(void)>(dlsym(handle, "MNNRegisterQNNRuntime"));
        if (!reg_fn) {
            fprintf(stderr, "[NPU/QNN] Symbol MNNRegisterQNNRuntime missing: %s\n", dlerror());
            return;
        }
        MNNQnnStatus st = reg_fn();
        if (st == MNN_QNN_STATUS_SUCCESS) {
            registered = true;
            fprintf(stderr, "[NPU/QNN] Registered Qualcomm QNN HTP runtime plugin successfully.\n");
        } else {
            fprintf(stderr, "[NPU/QNN] MNNRegisterQNNRuntime returned status=%d\n", static_cast<int>(st));
        }
    });
    return registered;
}
#endif

static inline unsigned char clamp_u8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 255.0f) return 255;
    return static_cast<unsigned char>(v + 0.5f);
}

} // namespace

MNNSR::MNNSR(int color_type, int decensor_mode) {
    this->decensor_mode = decensor_mode;
    if (decensor_mode > 0) {
        dcp = new DCP();
        return;
    }

    color = static_cast<ColorType>(color_type);
    if (color == ColorType::RGB)
        pretreat_ = std::shared_ptr<MNN::CV::ImageProcess>(
                MNN::CV::ImageProcess::create(MNN::CV::BGR, MNN::CV::RGB, meanVals_, 3, normVals_,
                                              3));
    else if (color == ColorType::GRAY || color == ColorType::Gray2YCbCr ||
             color == ColorType::Gray2YUV) {
        model_channel = 1;
        pretreat_ = std::shared_ptr<MNN::CV::ImageProcess>(
                MNN::CV::ImageProcess::create(MNN::CV::BGR, MNN::CV::GRAY, meanVals_, 3, normVals_,
                                              3));
    } else if (color == ColorType::YCbCr) {
        pretreat_ = std::shared_ptr<MNN::CV::ImageProcess>(
                MNN::CV::ImageProcess::create(MNN::CV::BGR, MNN::CV::YCrCb, meanVals_, 3, normVals_,
                                              3));
    } else if (color == ColorType::YUV) {
        pretreat_ = std::shared_ptr<MNN::CV::ImageProcess>(
                MNN::CV::ImageProcess::create(MNN::CV::BGR, MNN::CV::YUV, meanVals_, 3, normVals_,
                                              3));
    } else {
        fprintf(stderr, "color space error\n");
        exit(1);
    }

}

MNNSR::~MNNSR() {
    if (decensor_mode > 0) {
        delete dcp;
        dcp = nullptr;
        return;
    }
    release_session_resources();
}

void MNNSR::release_session_resources() {
    if (input_tensor) {
        MNN::Tensor::destroy(input_tensor);
        input_tensor = nullptr;
    }
    if (output_tensor) {
        MNN::Tensor::destroy(output_tensor);
        output_tensor = nullptr;
    }
    if (interpreter) {
        if (session) {
            interpreter->releaseSession(session);
            session = nullptr;
        }
        interpreter->releaseModel();
        MNN::Interpreter::destroy(interpreter);
        interpreter = nullptr;
    }
    interpreter_input = nullptr;
    interpreter_output = nullptr;
    input_buffer = nullptr;
    output_buffer = nullptr;
}

bool MNNSR::try_create_session(const std::string& modelpath, MNNForwardType target_backend,
                               bool use_cache, bool nchw) {
    release_session_resources();

    MNN::ScheduleConfig config;
    MNN::BackendConfig backendConfig;
    backendConfig.memory = MNN::BackendConfig::Memory_High;
    backendConfig.power = MNN::BackendConfig::Power_High;
    backendConfig.precision = MNN::BackendConfig::Precision_Low;

#ifdef __ANDROID__
    static MNNQnnDiagnosticsV1 qnnDiag{};
    MNNQnnBackendConfigV1 qnnConfig{};
    std::string abs_runtime_dir = runtime_dir;
    {
        char resolved[PATH_MAX];
        if (realpath(runtime_dir.c_str(), resolved) != nullptr) {
            abs_runtime_dir = resolved;
        }
    }
    if (target_backend == MNN_FORWARD_QNN) {
        if (!ensure_qnn_runtime_registered(abs_runtime_dir)) {
            return false;
        }
        memset(&qnnDiag, 0, sizeof(qnnDiag));
        qnnDiag.structSize = sizeof(MNNQnnDiagnosticsV1);
        qnnDiag.version = MNN_QNN_CONFIG_VERSION;
        qnnConfig.structSize = sizeof(MNNQnnBackendConfigV1);
        qnnConfig.version = MNN_QNN_CONFIG_VERSION;
        qnnConfig.flags = MNN_QNN_CONFIG_NONE;
        qnnConfig.runtime = MNN_QNN_RUNTIME_HTP;
        qnnConfig.runtimeLibraryDirectory = abs_runtime_dir.c_str();
        qnnConfig.acceleratorResourceDirectory = abs_runtime_dir.c_str();
        qnnConfig.diagnostics = &qnnDiag;
        backendConfig.sharedContext = &qnnConfig;
    }
#endif

    config.backendConfig = &backendConfig;
    config.type = target_backend;

    int cpu_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    if (target_backend == MNN_FORWARD_CPU) {
        config.numThread = cpu_threads;
        config.backupType = MNN_FORWARD_CPU;
    } else if (target_backend == MNN_FORWARD_OPENCL) {
        config.mode = MNN_GPU_TUNING_FAST | MNN_GPU_MEMORY_BUFFER | MNN_GPU_RECORD_BATCH;
        config.numThread = 4;
        config.backupType = MNN_FORWARD_CPU;
    } else if (target_backend == MNN_FORWARD_VULKAN) {
        config.mode = MNN_GPU_TUNING_FAST | MNN_GPU_RECORD_BATCH;
        config.numThread = 4;
        config.backupType = MNN_FORWARD_CPU;
    } else if (target_backend == MNN_FORWARD_QNN || target_backend == MNN_FORWARD_NN) {
        config.numThread = 4;
        // Fallback any unsupported op to CPU (or OpenCL) safely
        config.backupType = MNN_FORWARD_CPU;
    } else {
        config.numThread = 4;
        config.backupType = MNN_FORWARD_CPU;
    }

    fprintf(stderr, "try backend: %s, color type: %s, cpu_cores: %d\n",
            get_backend_name(config.type).c_str(), colorTypeToStr(color), cpu_threads);

    const auto start = std::chrono::high_resolution_clock::now();

    interpreter = MNN::Interpreter::createFromFile(modelpath.c_str());
    if (interpreter == nullptr) {
        fprintf(stderr, "interpreter null for %s\n", modelpath.c_str());
        return false;
    }

    // Use backend-specific disk cache for GPU/NPU so shader/graph compilation is amortized
    std::string cachefile;
    bool enable_disk_cache = use_cache && (target_backend == MNN_FORWARD_OPENCL ||
                                           target_backend == MNN_FORWARD_VULKAN);
    if (enable_disk_cache) {
        cachefile = modelpath + ".b" + std::to_string(static_cast<int>(target_backend)) + ".cache";
        interpreter->setCacheFile(cachefile.c_str());
    }

    session = interpreter->createSession(config);
    if (session == nullptr) {
        fprintf(stderr, "[fallback] createSession failed for backend %s\n",
                get_backend_name(target_backend).c_str());
        release_session_resources();
        return false;
    }

    interpreter_input = interpreter->getSessionInput(session, nullptr);
    if (interpreter_input == nullptr) {
        release_session_resources();
        return false;
    }
    auto dims = interpreter_input->shape();
    if (dims.size() != 4) {
        fprintf(stderr, "model input tensor shape error, expect 4 dims, but got %zu\n", dims.size());
        release_session_resources();
        return false;
    }
    if (dims[2] > 0 && dims[3] > 0 && dims[2] == dims[3]) {
        if (static_cast<uint>(dims[2]) != tilesize) {
            fprintf(stderr, "fix tilesize %u -> %d, model input shape:[%d, %d, %d, %d]\n",
                    tilesize, dims[2], dims[0], dims[1], dims[2], dims[3]);
            tilesize = dims[2];
        }
    }

    interpreter->resizeTensor(interpreter_input, 1, model_channel, tilesize, tilesize);
    interpreter->resizeSession(session);
    interpreter_output = interpreter->getSessionOutput(session, nullptr);
    if (interpreter_output == nullptr) {
        release_session_resources();
        return false;
    }

    // Verify that requested NPU backend actually took effect (didn't silently drop entirely to CPU)
    MNNForwardType backendType[2] = {MNN_FORWARD_CPU, MNN_FORWARD_CPU};
    interpreter->getSessionInfo(session, MNN::Interpreter::BACKENDS, backendType);
    if ((target_backend == MNN_FORWARD_QNN || target_backend == MNN_FORWARD_NN) &&
        backendType[0] != target_backend) {
        fprintf(stderr, "[fallback] requested %s but session resolved to %s; falling back to GPU\n",
                get_backend_name(target_backend).c_str(), get_backend_name(backendType[0]).c_str());
        release_session_resources();
        return false;
    }

    if (nchw) {
        input_tensor = new MNN::Tensor(interpreter_input, MNN::Tensor::CAFFE);
        output_tensor = new MNN::Tensor(interpreter_output, MNN::Tensor::CAFFE);
    } else {
        input_tensor = new MNN::Tensor(interpreter_input, MNN::Tensor::TENSORFLOW);
        output_tensor = new MNN::Tensor(interpreter_output, MNN::Tensor::TENSORFLOW);
    }

    input_buffer = input_tensor->host<float>();
    output_buffer = output_tensor->host<float>();

    // For NPU backends, validate a zero-filled warmup inference to guarantee op/graph execution
    // succeeds cleanly before committing; if QNN/NNAPI fails on an op, fall back gracefully to GPU!
    if (target_backend == MNN_FORWARD_QNN || target_backend == MNN_FORWARD_NN) {
        memset(input_buffer, 0, input_tensor->size());
        interpreter_input->copyFromHostTensor(input_tensor);
        MNN::ErrorCode err = interpreter->runSession(session);
        if (err != MNN::NO_ERROR) {
#ifdef __ANDROID__
            if (target_backend == MNN_FORWARD_QNN) {
                fprintf(stderr, "[NPU/QNN diag] stage=%d code=%d native=%lld msg=%s\n",
                        static_cast<int>(qnnDiag.stage), qnnDiag.code,
                        static_cast<long long>(qnnDiag.nativeCode), qnnDiag.message);
            }
#endif
            fprintf(stderr, "[fallback] warmup runSession failed on %s (err=%d); falling back to GPU\n",
                    get_backend_name(target_backend).c_str(), static_cast<int>(err));
            release_session_resources();
            return false;
        }
    }

    float memoryUsage = 0.0f;
    interpreter->getSessionInfo(session, MNN::Interpreter::MEMORY, &memoryUsage);
    float flops = 0.0f;
    interpreter->getSessionInfo(session, MNN::Interpreter::FLOPS, &flops);

    if (enable_disk_cache) {
        interpreter->updateCacheFile(session);
    }

    active_backend = backendType[0];
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - start);
    fprintf(stderr, "load model %.3f s, session memory %sB, flops %s, ",
            static_cast<double>(duration.count()) / 1000.0,
            float2str(memoryUsage, 6).c_str(),
            float2str(flops, 6).c_str());

    if (backendType[0] == MNN_FORWARD_CPU)
        fprintf(stderr, "backend: CPU, numThread=%d\n", config.numThread);
    else
        fprintf(stderr, "backend: %s (backup: %s)\n",
                get_backend_name(backendType[0]).c_str(),
                get_backend_name(backendType[1]).c_str());

    return true;
}

#if _WIN32
#include <codecvt>
int MNNSR::load(const std::wstring& modelpath_w, bool cachemodel, const bool nchw)
#else
int MNNSR::load(const std::string &modelpath, bool cachemodel, const bool nchw)
#endif
{
    if (decensor_mode > 0) {
#if _WIN32
        return dcp->load(modelpath_w, cachemodel, nchw);
#else
        return dcp->load(modelpath, cachemodel, nchw);
#endif
    }
#if _WIN32
    std::string modelpath = std::wstring_convert<std::codecvt_utf8<wchar_t>>().to_bytes(modelpath_w);
#endif

    this->cachemodel = cachemodel;

    // Build ordered backend fallback chain:
    // - Smart Auto mode (default):
    //   * Qualcomm Snapdragon -> QNN HTP NPU -> OpenCL GPU -> Vulkan GPU -> CPU
    //   * Google Tensor       -> NNAPI NPU   -> OpenCL GPU -> Vulkan GPU -> CPU
    //   * Other SoCs          -> OpenCL GPU  -> Vulkan GPU -> CPU (NO NPU!)
    // - Explicit backend mode: try requested backend first, then fallback to OpenCL -> Vulkan -> CPU
    std::vector<MNNForwardType> candidates;
    if (auto_backend) {
        auto hw = realsr_hw::detect_device_hardware();
        fprintf(stderr, "[Device] SoC=%s (%s, platform=%s, ram=%dMB), NPU=%s\n",
                realsr_hw::soc_vendor_name(hw.vendor),
                hw.soc_model.empty() ? hw.hardware.c_str() : hw.soc_model.c_str(),
                hw.board_platform.c_str(),
                hw.total_ram_mb,
                hw.npu_supported ? "ENABLED" : "DISABLED");
        if (hw.npu_supported) {
            if (hw.preferred_npu == realsr_hw::NpuBackendKind::QUALCOMM_QNN_HTP) {
                candidates.push_back(MNN_FORWARD_QNN);
            } else if (hw.preferred_npu == realsr_hw::NpuBackendKind::ANDROID_NNAPI) {
                candidates.push_back(MNN_FORWARD_NN);
            }
        }
        candidates.push_back(MNN_FORWARD_OPENCL);
        candidates.push_back(MNN_FORWARD_VULKAN);
        candidates.push_back(MNN_FORWARD_CPU);
    } else {
        candidates.push_back(backend_type);
        if (backend_type != MNN_FORWARD_OPENCL && backend_type != MNN_FORWARD_CPU)
            candidates.push_back(MNN_FORWARD_OPENCL);
        if (backend_type != MNN_FORWARD_VULKAN && backend_type != MNN_FORWARD_CPU)
            candidates.push_back(MNN_FORWARD_VULKAN);
        if (backend_type != MNN_FORWARD_CPU)
            candidates.push_back(MNN_FORWARD_CPU);
    }

    for (MNNForwardType cand : candidates) {
        if (try_create_session(modelpath, cand, cachemodel, nchw)) {
            return 0;
        }
    }

    fprintf(stderr, "Failed to initialize MNN session on any backend!\n");
    return -1;
}


cv::Mat MNNSR::TensorToCvMat(void) {
    interpreter_output->copyToHostTensor(output_tensor);
    const int C = output_tensor->channel();
    const int H = output_tensor->height();
    const int W = output_tensor->width();
    const float *data = output_tensor->host<float>();
    const int HW = H * W;

    if (C == 1) {
        output_tile_buf_.create(H, W, CV_8UC3);
        unsigned char* dst = output_tile_buf_.data;
        for (int i = 0; i < HW; ++i) {
            unsigned char v = clamp_u8(data[i] * 255.0f);
            dst[i * 3 + 0] = v;
            dst[i * 3 + 1] = v;
            dst[i * 3 + 2] = v;
        }
        return output_tile_buf_;
    }

    // Fast single-pass planar RGB/YCbCr float [0..1] -> interleaved BGR uint8 [0..255]
    // Eliminates per-tile vector<cv::Mat>, cv::merge, and convertTo heap allocations!
    output_tile_buf_.create(H, W, CV_8UC3);
    unsigned char* dst = output_tile_buf_.data;
    const float* p0 = data;
    const float* p1 = data + HW;
    const float* p2 = data + 2 * HW;

    if (color == RGB) {
        // Planar RGB -> interleaved BGR
        int i = 0;
#if defined(__aarch64__)
        const float32x4_t v255 = vdupq_n_f32(255.0f);
        const float32x4_t v0 = vdupq_n_f32(0.0f);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        for (; i + 8 <= HW; i += 8) {
            float32x4_t r0 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p0 + i), v255), v0), v255);
            float32x4_t g0 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p1 + i), v255), v0), v255);
            float32x4_t b0 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p2 + i), v255), v0), v255);
            float32x4_t r1 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p0 + i + 4), v255), v0), v255);
            float32x4_t g1 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p1 + i + 4), v255), v0), v255);
            float32x4_t b1 = vminq_f32(vmaxq_f32(vmlaq_f32(vhalf, vld1q_f32(p2 + i + 4), v255), v0), v255);

            uint16x8_t ru = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(r0)), vqmovn_u32(vcvtq_u32_f32(r1)));
            uint16x8_t gu = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(g0)), vqmovn_u32(vcvtq_u32_f32(g1)));
            uint16x8_t bu = vcombine_u16(vqmovn_u32(vcvtq_u32_f32(b0)), vqmovn_u32(vcvtq_u32_f32(b1)));

            uint8x8x3_t bgr;
            bgr.val[0] = vqmovn_u16(bu);
            bgr.val[1] = vqmovn_u16(gu);
            bgr.val[2] = vqmovn_u16(ru);
            vst3_u8(dst + i * 3, bgr);
        }
#endif
        for (; i < HW; ++i) {
            dst[i * 3 + 0] = clamp_u8(p2[i] * 255.0f);
            dst[i * 3 + 1] = clamp_u8(p1[i] * 255.0f);
            dst[i * 3 + 2] = clamp_u8(p0[i] * 255.0f);
        }
        return output_tile_buf_;
    }

    // Non-RGB color spaces (YCbCr / YUV / BGR)
    for (int i = 0; i < HW; ++i) {
        dst[i * 3 + 0] = clamp_u8(p0[i] * 255.0f);
        dst[i * 3 + 1] = clamp_u8(p1[i] * 255.0f);
        dst[i * 3 + 2] = clamp_u8(p2[i] * 255.0f);
    }
    if (color == YCbCr) {
        cv::cvtColor(output_tile_buf_, output_tile_buf_, cv::COLOR_YCrCb2BGR);
    } else if (color == YUV) {
        cv::cvtColor(output_tile_buf_, output_tile_buf_, cv::COLOR_YUV2BGR);
    }
    return output_tile_buf_;
}

// In mnnsr.cpp
// Replace the entire MNNSR::process function with this new version.

int MNNSR::process(const cv::Mat& inimage, cv::Mat& outimage, const cv::Mat& mask) {
    int skiped_tile = 0;
    cv::Mat inMask;
    if (mask.empty()) {
        inMask = cv::Mat();
    }
    else {
        cv::resize(mask, inMask, inimage.size(), 0, 0, cv::INTER_AREA);
    }

    int inWidth = inimage.cols;
    int inHeight = inimage.rows;

    int outWidth = inWidth * scale;
    int outHeight = inHeight * scale;

    // 每个tile的有效大小
    int tileWidth = tilesize - prepadding * 2;
    int tileHeight = tilesize - prepadding * 2;


    uint xtiles = (inWidth + tileWidth - 1) / tileWidth;
    uint ytiles = (inHeight + tileHeight - 1) / tileHeight;


    uint xPrepadding = prepadding, yPrepadding = prepadding;

    // 待重新分配的像素数
    int left = inWidth % tileWidth;
    if (xtiles > 1 && left > 0) {
        //        fprintf(stderr, "process, xtiles=( (%d + %d - 1) / %d)=%d, left=%d, prepadding=%d\n",
        //                inWidth, tileWidth, tileWidth, xtiles, left, prepadding);
        if (left < prepadding) {
            // 倒数第2个tile的prepadding已经包含了推理结果
            xtiles--;
        }
        else {
            if ((left + 1) / 2 <= prepadding)
                xtiles--;
            // xtiles * (tilesize - 2 * xPrepadding) + xPrepadding = inWidth
            xPrepadding = (xtiles * tilesize - inWidth) / (2 * xtiles - 1);
            tileWidth = tilesize - xPrepadding * 2;
        }
    }
    left = inHeight % tileHeight;
    if (ytiles > 1 && left > 0) {
        if (left < prepadding) {
            // 倒数第2个tile的prepadding已经包含了推理结果
            ytiles--;
        }
        else {
            if ((left + 1) / 2 <= prepadding)
                ytiles--;
            // ytiles * (tilesize - 2 * yPrepadding) + yPrepadding = inHeight
            yPrepadding = (ytiles * tilesize - inHeight) / (2 * ytiles - 1);
            tileHeight = tilesize - yPrepadding * 2;
        }
    }

    fprintf(stderr,
        "process tiles: %d x %d, tilesize: %d -> %d %d, prepadding: %d -> %d %d\n",
        xtiles, ytiles, tilesize, tileWidth, tileHeight, prepadding, xPrepadding, yPrepadding);

    high_resolution_clock::time_point begin = high_resolution_clock::now();
    high_resolution_clock::time_point time_print_progress;

    //    cv::Mat imageOut(outHeight, outWidth, inimage.type()); // 填充灰色背景

    for (uint yi = 0; yi < ytiles; yi++) {
        // 从inimage中裁剪出含padding的tile （但是四边的tile需要再次padding）
        int in_tile_y0 = (yi * tileHeight - yPrepadding);
        if (in_tile_y0 < 0)
            in_tile_y0 = 0;
        int in_tile_y1 = (yi + 1) * tileHeight + yPrepadding;
        if (in_tile_y1 > inHeight)
            in_tile_y1 = inHeight;
        // 从tile推理结果去除padding部分
        int out_tile_y0 = scale * yPrepadding;

        // 绘制到outimage的位置
        int out_y0 = yi * tileHeight * scale;
        int out_tile_h = (yi + 1 == ytiles) ? inHeight * scale - out_y0 : tileHeight * scale;

        for (uint xi = 0; xi < xtiles; xi++) {


            if (!inMask.empty()) {
                int x0 = xi * tileWidth, x = xi == xtiles - 1 ? inWidth - xi * tileWidth :
                    tileWidth, y0 = yi * tileHeight, y =
                    yi == ytiles - 1 ? inHeight - yi * tileHeight : tileHeight;
                cv::Mat maskTile = inMask(cv::Rect(x0, y0, x, y));

                // 判断maskTile是否全部为0
                if (cv::countNonZero(maskTile) == 0) {
                    // 如果maskTile全部为0，跳过该tile
                    cv::Mat inputTile = inimage(
                        cv::Rect(x0, y0, x, y));
                    cv::Mat outputTile;
                    cv::resize(inputTile, outputTile, cv::Size(x * scale, y * scale), 0, 0,
                        cv::INTER_CUBIC);

                    outputTile.copyTo(
                        outimage(cv::Rect(x0 * scale, y0 * scale, outputTile.cols,
                            outputTile.rows)));
                    skiped_tile++;
                    continue;
                }
            }


            // 从inimage中裁剪出含padding的tile （但是四边的tile需要再次padding）
            int in_tile_x0 = (xi * tileWidth - xPrepadding);
            if (in_tile_x0 < 0)
                in_tile_x0 = 0;
            int in_tile_x1 = ((xi + 1) * tileWidth + xPrepadding);
            if (in_tile_x1 > inWidth)
                in_tile_x1 = inWidth;

            // 从tile推理结果去除padding部分
            int out_tile_x0 = scale * xPrepadding;

            // 绘制到outimage的位置
            int out_x0 = xi * tileWidth * scale;
            int out_tile_w = (xi + 1 == xtiles) ? inWidth * scale - out_x0 : tileWidth * scale;

            cv::Mat inputTile = inimage(cv::Rect(in_tile_x0, in_tile_y0, in_tile_x1 - in_tile_x0,
                in_tile_y1 - in_tile_y0));

            int effective_in_cols = static_cast<int>(tilesize);
            if (inputTile.cols < static_cast<int>(tilesize) || inputTile.rows < static_cast<int>(tilesize)) {
                int t = (yi == 0) ? static_cast<int>(yPrepadding) : 0;
                int b = static_cast<int>(tilesize) + in_tile_y0 - in_tile_y1 - t;
                int l = (xi == 0) ? static_cast<int>(xPrepadding) : 0;
                int r = static_cast<int>(tilesize) + in_tile_x0 - in_tile_x1 - l;
                cv::copyMakeBorder(inputTile, padded_tile_buf_, std::max(0, t), std::max(0, b),
                                   std::max(0, l), std::max(0, r), cv::BORDER_REPLICATE);
                pretreat_->convert(padded_tile_buf_.data, padded_tile_buf_.cols, padded_tile_buf_.rows,
                    static_cast<int>(padded_tile_buf_.step), input_tensor);
                effective_in_cols = padded_tile_buf_.cols;
            }
            else {
                // Zero-copy direct ROI conversion using row stride (inputTile.step)
                pretreat_->convert(inputTile.data, inputTile.cols, inputTile.rows,
                    static_cast<int>(inputTile.step), input_tensor);
                effective_in_cols = inputTile.cols;
            }

            interpreter_input->copyFromHostTensor(input_tensor);

            interpreter->runSession(session);
            cv::Mat outputTile = TensorToCvMat();


            if (!scale_checked) {
                if(scale< 1e-5){
                    fprintf(stderr, "[err] Invalid scale value: %d\n", scale);
                    return -1;
                }

                if (outputTile.cols != effective_in_cols * scale || outputTile.rows != effective_in_cols * scale) {
                    float actual_model_scale = static_cast<float>(outputTile.cols) / static_cast<float>(effective_in_cols);
                    if (actual_model_scale > 1e-5) { // Avoid division by zero or invalid scale
                        this->interp_scale = static_cast<float>(scale) / actual_model_scale;
                        fprintf(stderr,
                            "\n[warn] Model scale: x%.2f, Target scale: x%d, Apply interp scale x%.2f\n",
                            actual_model_scale, scale, this->interp_scale);
                    }
                }
                scale_checked = true; // Mark as checked to avoid re-calculating
            }

            // Apply interpolation if a scale mismatch was found
            if (std::abs(this->interp_scale - 1.0f) > 1e-5) {
                cv::Mat tempTile;
                // Resize the model's output to match the target scale
                cv::resize(outputTile, tempTile, cv::Size(), this->interp_scale, this->interp_scale, cv::INTER_CUBIC);
                outputTile = tempTile;
            }

            // After potential resizing, the outputTile should have dimensions corresponding to the target 'scale'.
            // Now, we double-check if the final tile size is as expected before cropping.
            if (outputTile.cols != tilesize * scale || outputTile.rows != tilesize * scale) {
                fprintf(stderr,
                    "[err] Post-interpolation tile size is still incorrect. Expected %dx%d, but got %dx%d. Aborting.\n",
                    tilesize * scale, tilesize * scale, outputTile.cols, outputTile.rows);
                return -1; // Critical error if even after correction the size is wrong
            }
            // --- END: MODIFIED LOGIC ---


            cv::Rect cropRect(out_tile_x0, out_tile_y0, out_tile_w, out_tile_h);
            cv::Mat croppedTile = outputTile(cropRect);

            croppedTile.copyTo(
                outimage(cv::Rect(out_x0, out_y0, croppedTile.cols, croppedTile.rows)));


            high_resolution_clock::time_point end = high_resolution_clock::now();
            double time_span_print_progress = duration_cast<duration<double>>(
                end - time_print_progress).count();
            float progress_tile = (float)(yi * xtiles + xi + 1);
            if (time_span_print_progress > 0.5 || (yi + 1 == ytiles && xi + 3 > xtiles)) {
                double progress = progress_tile / (ytiles * xtiles);
                // progress2 用于计算剩余时间，由于跳过的tile不会运行这段函数，因此不会出现分母为0或者分子为0的情况
                double progress2 = (progress_tile - skiped_tile) / (ytiles * xtiles - skiped_tile);
                double time_span = duration_cast<duration<double>>(end - begin).count();
#ifdef __ANDROID__
                fprintf(stderr, "%5.2f%%\t[%5.2fs /%5.2f ETA]\n", progress * 100, time_span,
                    time_span / progress2 - time_span);
#else
                fprintf(stderr, " %5.2f%%\t[%5.2fs /%5.2f ETA]   \r", progress * 100, time_span,
                    time_span / progress2 - time_span);
                fflush(stderr);
#endif

                time_print_progress = end;
            }

        }
    }

#ifndef __ANDROID__
    fprintf(stderr, "                                        \r");
#endif // !__ANDROID__


    if (color == Gray2YUV) {
        // Keep SR Y channel from outimage and merge bicubic-upscaled U/V channels from inimage
        cv::Mat yuv_in, yuv_up, sr_yuv;
        cv::cvtColor(inimage, yuv_in, cv::COLOR_BGR2YUV);
        cv::resize(yuv_in, yuv_up, cv::Size(inimage.cols * scale, inimage.rows * scale), 0, 0, cv::INTER_CUBIC);
        cv::cvtColor(outimage, sr_yuv, cv::COLOR_BGR2YUV);
        std::vector<cv::Mat> ch_up, ch_sr;
        cv::split(yuv_up, ch_up);
        cv::split(sr_yuv, ch_sr);
        ch_up[0] = ch_sr[0];
        cv::merge(ch_up, yuv_up);
        cv::cvtColor(yuv_up, outimage, cv::COLOR_YUV2BGR);
    }
    else if (color == Gray2YCbCr) {
        cv::Mat ycc_in, ycc_up, sr_ycc;
        cv::cvtColor(inimage, ycc_in, cv::COLOR_BGR2YCrCb);
        cv::resize(ycc_in, ycc_up, cv::Size(inimage.cols * scale, inimage.rows * scale), 0, 0, cv::INTER_CUBIC);
        cv::cvtColor(outimage, sr_ycc, cv::COLOR_BGR2YCrCb);
        std::vector<cv::Mat> ch_up, ch_sr;
        cv::split(ycc_up, ch_up);
        cv::split(sr_ycc, ch_sr);
        ch_up[0] = ch_sr[0];
        cv::merge(ch_up, ycc_up);
        cv::cvtColor(ycc_up, outimage, cv::COLOR_YCrCb2BGR);
    }


    return 0;
}

#include "mnnsr.h"
#include "utils.hpp"
#include <thread>

#include "MNN/ErrorCode.hpp"


#include <opencv2/opencv.hpp>
#include <vector>
/**
 * @brief Detects and removes mosaic censorship from an image.
 *
 * @param inimage Input image (BGR or BGRA).
 * @param outimage Output image with mosaic removed (same format as input).
 * @return 0 on success, -1 on failure or if no mosaic was detected.
 */
int MNNSR::decensor(const cv::Mat &inimage, cv::Mat &outimage, const bool det_box) {

    if (decensor_mode > 0) {
        outimage = dcp->decensor(inimage, inimage, false);
        return 0;
    }


    if (inimage.empty()) {
        fprintf(stderr, "decensor error: Input image is empty.\n");
        return -1;
    }

    // --- Constants (matching detectMosaicResolution logic) ---
    // Kept original names where possible, added comments based on detectMosaicResolution
    const int GBlur = 5;         // Gaussian blur kernel size (must be odd)
    const int CannyTr1 = 8;      // Canny lower threshold
    const int CannyTr2 = 30;     // Canny upper threshold
    const int LowRange = 2;      // Minimum mosaic block size to check
    const int HighRange = 32;    // Maximum mosaic block size to check
    const float DetectionTr = 0.29f; // Threshold for template matching correlation (kept float)

    // Validate Gaussian blur kernel size (from detectMosaicResolution)
    if (GBlur % 2 == 0 || GBlur <= 0) {
        fprintf(stderr,
                "decensor error: GBlur_kernel_size must be a positive odd number. Got %d.\n",
                GBlur);
        // Can't proceed with invalid blur kernel, but detection might still work somewhat without it.
        // Let's just warn for now, as the Canny step might still provide useful input.
        // If we wanted strict failure on bad constants, we would return -1 here.
    }

    // --- 1. Preprocessing for Detection ---
    cv::Mat img_detection_input; // Will be CV_8U after processing
    int original_channels = inimage.channels();

    // Convert input to BGR (or keep BGR if already) for color space conversions
    cv::Mat img_bgr;
    if (original_channels == 4) {
        cv::cvtColor(inimage, img_bgr, cv::COLOR_BGRA2BGR);
    } else if (original_channels == 3) {
        img_bgr = inimage.clone(); // Assuming BGR input
    } else {
        fprintf(stderr,
                "decensor error: Unsupported number of channels (%d). Input must be 3 (BGR) or 4 (BGRA).\n",
                original_channels);
        return -1;
    }

    // Convert to grayscale
    cv::Mat img_gray;
    cv::cvtColor(img_bgr, img_gray, cv::COLOR_BGR2GRAY);

    // Canny edge detection
    cv::Canny(img_gray, img_detection_input, CannyTr1, CannyTr2);

    // Invert edges: non-edges become bright (255), edges become dark (0)
    img_detection_input = 255 - img_detection_input; // In-place inversion

    // Gaussian Blur (on the inverted edges)
    cv::GaussianBlur(img_detection_input, img_detection_input, cv::Size(GBlur, GBlur), 0);

    // --- 2. Pattern Generation and Matching ---

    // Pattern vector size: HighRange + 2. Indices 0 to HighRange+1.
    // We only generate patterns for masksize from LowRange+2 up to HighRange+2.
    // Index for masksize M is M - 2. Relevant indices are [LowRange, HighRange].
    std::vector<cv::Mat> patterns(HighRange + 2);

    // Loop through potential mask sizes, matching detectMosaicResolution's loop range
    // Note: Loop is reversed compared to original decensor, matching detectMosaicResolution
    fprintf(stderr, "decensor: Generating patterns for mask sizes from %d down to %d...\n",
            HighRange + 2, LowRange + 2);
    for (int masksize = HighRange + 2; masksize >= LowRange + 2; --masksize) {
        int pattern_idx = masksize - 2; // Index in patterns vector [LowRange, HighRange]

        // Pattern size calculation from detectMosaicResolution: 2*masksize + 3
        int pattern_size = 2 * masksize + 3;

        // Check if pattern size is larger than the image. If so, it cannot be matched.
        if (pattern_size > img_detection_input.cols || pattern_size > img_detection_input.rows) {
            fprintf(stderr,
                    "decensor warning: Pattern size %d for masksize %d exceeds image dimensions (%dx%d). Skipping pattern creation and matching.\n",
                    pattern_size, masksize, img_detection_input.cols, img_detection_input.rows);
            // patterns[pattern_idx] will remain empty, which is handled below.
            continue;
        }

        // Create CV_8U pattern (Grayscale), matching the type of img_detection_input
        cv::Mat pattern = cv::Mat(pattern_size, pattern_size, CV_8U,
                                  cv::Scalar(255)); // White background

        // Draw black lines (0) with thickness 1, starting at index 2, stepping by masksize - 1
        // This directly implements the drawing logic from detectMosaicResolution
        for (int i = 2; i < pattern_size; i += masksize - 1) {
            cv::line(pattern, cv::Point(i, 0), cv::Point(i, pattern_size - 1), cv::Scalar(0),
                     1); // Vertical line
        }
        for (int j = 2; j < pattern_size; j += masksize - 1) {
            cv::line(pattern, cv::Point(0, j), cv::Point(pattern_size - 1, j), cv::Scalar(0),
                     1); // Horizontal line
        }
        patterns[pattern_idx] = pattern; // Store the created pattern (CV_8U)
    }
    fprintf(stderr, "decensor: Pattern generation complete.\n");


    // Mask to mark detected mosaic regions (CV_8U, 255 = mosaic, 0 = non-mosaic)
    // This mask will be used later to blend the processed region back.
    cv::Mat card_mask = cv::Mat::zeros(inimage.size(), CV_8U);

    // resolutions vector stores the count of matches for each potential masksize.
    // Size HighRange+3 (indices 0 to HighRange+2) initialized to 0.
    // Count for masksize M is stored at index M - 1. Relevant indices [LowRange+1, HighRange+1].
    // This matches the indexing structure used in detectMosaicResolution's analysis section.
    std::vector<int> resolutions(HighRange + 3, 0);

    fprintf(stderr, "decensor: Starting template matching...\n");

    // Loop through potential mask sizes again (matching pattern loop range)
    for (int masksize = HighRange + 2; masksize >= LowRange + 2; --masksize) {
        int pattern_idx = masksize - 2;      // Index in patterns vector [LowRange, HighRange]
        int resolution_idx =
                masksize - 1;   // Index in resolutions vector [LowRange+1, HighRange+1]

        // Ensure indices are within bounds (defensive check)
        if (pattern_idx < 0 || pattern_idx >= patterns.size() ||
            resolution_idx < 0 || resolution_idx >= resolutions.size()) {
            // Should not happen with correct constants and logic, but check anyway
            fprintf(stderr,
                    "decensor Error: Index calculation out of bounds during matching. pattern_idx=%d, resolution_idx=%d. Skipping masksize %d.\n",
                    pattern_idx, resolution_idx, masksize);
            continue;
        }

        // Skip if pattern was not created (e.g., too large for image)
        if (patterns[pattern_idx].empty()) {
            continue;
        }

        cv::Mat templateImg = patterns[pattern_idx]; // Already CV_8U

        int w = templateImg.cols;
        int h = templateImg.rows;

        // Ensure template is smaller than or equal to the image dimensions (redundant with pattern creation check, but safe)
        if (w > img_detection_input.cols || h > img_detection_input.rows) {
            // Should not happen if patterns[pattern_idx].empty() check works, but safe
            continue;
        }

        cv::Mat img_detection_result; // Result of matchTemplate (CV_32F)
        // Match the processed image (inverted, blurred edges) against the pattern (dark lines on white)
        cv::matchTemplate(img_detection_input, templateImg, img_detection_result,
                          cv::TM_CCOEFF_NORMED);

        // Threshold the result to find locations above the detection threshold
        cv::Mat detection_locations_mask; // CV_8U, 255 for matches, 0 otherwise
        cv::threshold(img_detection_result, detection_locations_mask, DetectionTr, 255,
                      cv::THRESH_BINARY);

        // Find all points that are above the threshold
        std::vector<cv::Point> points;
        cv::findNonZero(detection_locations_mask, points);

        int rects = points.size(); // Count of good matches for this masksize
        resolutions[resolution_idx] = rects; // Store count at index masksize - 1

        // Draw detected rectangles onto the card_mask (for visualization/masking later)
        // Draw white filled rectangles (255) on the CV_8U mask
        for (const auto &pt: points) {
            // Check bounds before drawing rectangle
            if (pt.x >= 0 && pt.y >= 0 && pt.x + w <= card_mask.cols &&
                pt.y + h <= card_mask.rows) {
                cv::rectangle(card_mask, pt, cv::Point(pt.x + w, pt.y + h), cv::Scalar(255),
                              -1); // Draw filled white rectangle
            } else {
                fprintf(stderr,
                        "decensor warning: Drawing rectangle out of bounds at (%d, %d) with size (%d, %d) for masksize %d. Skipping draw.\n",
                        pt.x, pt.y, w, h, masksize);
            }
        }
    }
    fprintf(stderr, "decensor: Template matching complete.\n");


    // --- 3. Calculating Dominant Mosaic Resolution ---

    // Check if any mosaic region was detected based on the populated resolutions vector
    // We check indices [LowRange + 1, HighRange + 1] which are where counts are stored.
    bool mosaic_detected_any_size = false;
    for (int i = LowRange + 1; i <= HighRange + 1; ++i) {
        if (i < resolutions.size() && resolutions[i] > 0) {
            mosaic_detected_any_size = true;
            break;
        }
    }

    if (!mosaic_detected_any_size) {
        // Also check the card_mask just in case findNonZero missed something, though unlikely
        if (cv::countNonZero(card_mask) == 0) {
            fprintf(stderr, "decensor: No mosaic regions detected. Copying input to output.\n");
            inimage.copyTo(outimage);
            return -1; // Indicate no mosaic found
        }
        // If mask has non-zero but resolutions don't, something unexpected happened.
        // Proceed anyway, maybe a very large pattern matched the whole image?
        fprintf(stderr,
                "decensor warning: card_mask has non-zero pixels, but no matches recorded in resolutions [LowRange+1, HighRange+1]. Proceeding with default resolution.\n");
    }

    fprintf(stderr, "decensor: Calculating resolution...\n");
    // Debugging: Print populated resolutions vector segment
    fprintf(stderr, "decensor: Resolutions counts (indices %d to %d): [", LowRange + 1,
            HighRange + 1);
    for (int i = LowRange + 1; i <= HighRange + 1; ++i) {
        if (i < resolutions.size()) { // Safety check
            fprintf(stderr, "%d%s", resolutions[i], i == HighRange + 1 ? "" : ", ");
        }
    }
    fprintf(stderr, "]\n");


    // Find local minima indices to define groups.
    // Matching detectMosaicResolution: find indices i where resolutions[i] < resolutions[i-1] AND resolutions[i] <= resolutions[i+1]
    // Loop range for finding minima is indices [1, resolutions.size() - 2], which is [1, HighRange + 1].
    // Add LowRange (index 2) and HighRange+2 (index HighRange+2) as boundary extrema.
    std::set<int> extrema_indices_set; // Use set to handle duplicates and keep sorted

    // Add boundary extrema as in detectMosaicResolution's final extrema list
    extrema_indices_set.insert(LowRange); // Index 2
    extrema_indices_set.insert(HighRange + 2); // Index HighRange + 2

    // Find true local minima within indices [1, HighRange + 1]
    for (int i = 1; i <= HighRange + 1; ++i) {
        // Ensure indices i-1, i, i+1 are valid
        if (i > 0 && i < resolutions.size() - 1) {
            // Strict less than left, less than or equal to right (matching detectMosaicResolution)
            if (resolutions[i] < resolutions[i - 1] && resolutions[i] <= resolutions[i + 1]) {
                extrema_indices_set.insert(i);
            }
        }
    }

    // Convert set to vector for easier indexing of groups
    std::vector<int> extrema_indices(extrema_indices_set.begin(), extrema_indices_set.end());

    // Debugging: Print final extrema indices
    fprintf(stderr, "decensor: Final Extrema indices defining groups: [");
    for (size_t i = 0; i < extrema_indices.size(); ++i) {
        fprintf(stderr, "%d%s", extrema_indices[i], i == extrema_indices.size() - 1 ? "" : ", ");
    }
    fprintf(stderr, "]\n");


    // Find the "biggest extrema group"
    int MosaicResolutionOfImage = HighRange + 1; // Default value
    int best_group_sum_score = -1; // Stores sum + int(sum*0.05)
    int best_group_max_val_score = -1; // Stores max_val + int(max_val*0.15)
    int best_original_index_of_max = -1; // The index in `resolutions` where the max count of the best group was found

    if (extrema_indices.size() < 2) {
        fprintf(stderr,
                "decensor: Not enough extrema points (%zu) to form groups. Cannot calculate resolution reliably. Using default HighRange + 1 (%d).\n",
                extrema_indices.size(), HighRange + 1);
        // Keep default resolution HighRange + 1
    } else {
        // Iterate through pairs of extrema indices to define groups [start_res_idx, end_res_idx] inclusive
        for (size_t i = 0; i < extrema_indices.size() - 1; ++i) {
            int group_start_res_index = extrema_indices[i];
            int group_end_res_index = extrema_indices[i + 1]; // Inclusive range [start, end]

            // Check bounds for group indices
            if (group_start_res_index < 0 || group_start_res_index >= (int) resolutions.size() ||
                group_end_res_index < 0 || group_end_res_index >= (int) resolutions.size() ||
                group_start_res_index > group_end_res_index) {
                fprintf(stderr,
                        "decensor ERROR: Invalid extrema group indices [%d, %d] for resolutions size %zu. Skipping group.\n",
                        group_start_res_index, group_end_res_index, resolutions.size());
                continue;
            }

            int current_group_sum = 0;
            int current_max_val_in_group = -1;
            int current_original_index_of_max_in_group = -1; // Index in `resolutions` for max of this group

            // Calculate sum and find max value + its original index within this group range
            for (int res_idx = group_start_res_index; res_idx <= group_end_res_index; ++res_idx) {
                current_group_sum += resolutions[res_idx];
                if (current_max_val_in_group == -1 ||
                    resolutions[res_idx] > current_max_val_in_group) {
                    current_max_val_in_group = resolutions[res_idx];
                    current_original_index_of_max_in_group = res_idx;
                } else if (resolutions[res_idx] == current_max_val_in_group) {
                    // Tie-breaker for max value within the group: prefer smaller index
                    if (current_original_index_of_max_in_group == -1 ||
                        res_idx < current_original_index_of_max_in_group) {
                        current_original_index_of_max_in_group = res_idx;
                    }
                }
            }

            // If the current group has no positive matches, skip it
            if (current_max_val_in_group <= 0) {
                // fprintf(stderr, "decensor: Skipping group [%d, %d] with no matches.\n", group_start_res_index, group_end_res_index);
                continue;
            }

            // Calculate scores based on Python's logic
            int current_sum_score = current_group_sum + static_cast<int>(current_group_sum * 0.05);
            int current_max_val_score =
                    current_max_val_in_group + static_cast<int>(current_max_val_in_group * 0.15);

            // Compare current group against the best found so far
            bool update_best = false;
            if (best_original_index_of_max == -1) { // First valid group
                update_best = true;
            } else {
                if (current_sum_score > best_group_sum_score) {
                    update_best = true;
                } else if (current_sum_score == best_group_sum_score) {
                    if (current_max_val_score > best_group_max_val_score) {
                        update_best = true;
                    } else if (current_max_val_score == best_group_max_val_score) {
                        // Tie-breaker: prefer group whose peak (max value) is at a smaller index
                        if (current_original_index_of_max_in_group < best_original_index_of_max) {
                            update_best = true;
                        }
                    }
                }
            }

            if (update_best) {
                best_group_sum_score = current_sum_score;
                best_group_max_val_score = current_max_val_score;
                best_original_index_of_max = current_original_index_of_max_in_group;
                // Debugging:
                // fprintf(stderr, "decensor: New best group found. Peak at res_idx %d (masksize %d). Sum Score %d, Max Score %d.\n",
                //         best_original_index_of_max, best_original_index_of_max + 1, best_group_sum_score, best_max_val_score);
            }
        } // End loop through extrema groups

        // Determine the final mosaic resolution from the best group's peak index
        if (best_original_index_of_max != -1) {
            // The index in `resolutions` corresponds to masksize = index + 1.
            // The index range for counts is [LowRange+1, HighRange+1].
            // So the masksize range is [LowRange+2, HighRange+2].
            MosaicResolutionOfImage = best_original_index_of_max + 1;

            // Python's final check: if MosaicResolutionOfImage == 0, set to HighRange+1.
            // Given our logic, it should be >= LowRange+2 if best_original_index_of_max != -1.
            // But keep check for safety/matching Python state.
            if (MosaicResolutionOfImage == 0) {
                fprintf(stderr,
                        "decensor: Calculated MosaicResolutionOfImage was unexpectedly 0. Setting to default HighRange + 1 (%d).\n",
                        HighRange + 1);
                MosaicResolutionOfImage = HighRange + 1;
            }

        } else {
            // No valid group found (e.g., no matches above threshold). Use default.
            fprintf(stderr,
                    "decensor: No clear best group found during resolution calculation. Using default HighRange + 1 (%d).\n",
                    HighRange + 1);
            // MosaicResolutionOfImage is already initialized to HighRange + 1
        }
    } // End if extrema_indices.size() >= 2


    {
        // 检测 cv::Mat card_mask 的每个连通的区域。如果区域的长、宽都小于 MosaicResolutionOfImage *1.5,则擦除这个区域。
        // 检测连通区域
        cv::Mat labels, stats, centroids;
        int num_labels = cv::connectedComponentsWithStats(card_mask, labels, stats, centroids, 8);
        int removed = 0;

        // 遍历所有连通区域（跳过背景0）
        for (int i = 1; i < num_labels; i++) {
            int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);

            // 如果区域尺寸小于阈值则擦除
            if (width < MosaicResolutionOfImage * 1.5 ||
                height < MosaicResolutionOfImage * 1.5) {
                cv::Mat region_mask = (labels == i);
                card_mask.setTo(0, region_mask); // 将该区域置为0
                removed++;
            }
        }

        if (removed > 0)
            fprintf(stderr, "decensor: Removed %d regions, total %d.\n", removed, num_labels);

    }

    // --- 4. ESRGAN Processing ---

    cv::Mat processed_region_esr; // Will hold the ESRGAN output resized to the target area size

    // Calculate downscale factor and number of SR loops
    int loops = std::round(std::log(MosaicResolutionOfImage) / std::log(scale));
    loops = std::max(1, loops); // Ensure at least one SR pass if mosaic is detected
    float total_model_upscale = std::pow(scale, loops);
    float pre_scale = total_model_upscale * 1.1 >= MosaicResolutionOfImage
                      ? 1.0f / MosaicResolutionOfImage
                      : sqrt(MosaicResolutionOfImage / total_model_upscale) /
                        MosaicResolutionOfImage;

    int Sx = static_cast<int>(inimage.cols * pre_scale);
    int Sy = static_cast<int>(inimage.rows * pre_scale);

    // Ensure Sx, Sy are at least 1
    Sx = std::max(1, Sx);
    Sy = std::max(1, Sy);


    fprintf(stderr, "decensor: Mosaic Resolution: %d, pre_scale=%.3f, loops=%d\n",
            MosaicResolutionOfImage, pre_scale, loops);

    cv::Mat shrinkedI;
    // Use INTER_AREA for downsampling, INTER_CUBIC for upsampling (later resize)
    cv::resize(inimage, shrinkedI, cv::Size(Sx, Sy), 0, 0, cv::INTER_AREA);

    cv::Mat esr_output_shrunken_scaled = shrinkedI; // Start the loop with the downscaled image
    cv::Mat out_mask;

    for (int i = 0; i < loops; i++) {
        cv::Mat current_esr_output(esr_output_shrunken_scaled.rows * scale,
                                   esr_output_shrunken_scaled.cols * scale,
                                   CV_8UC3);

        fprintf(stderr, "decensor: processing loop %d/%d, %d*%d -> %d*%d\n",
                i + 1, loops, esr_output_shrunken_scaled.rows, esr_output_shrunken_scaled.cols,
                current_esr_output.rows, current_esr_output.cols
        );
        if (process(esr_output_shrunken_scaled, current_esr_output, card_mask) != 0) {
            fprintf(stderr, "decensor error: MNNSR::process failed during SR loop %d.\n", i + 1);
            inimage.copyTo(outimage); // Fallback
            return -1;
        }

        cv::resize(inimage, esr_output_shrunken_scaled, current_esr_output.size(), 0, 0,
                   cv::INTER_AREA);
        cv::resize(card_mask, out_mask, current_esr_output.size(), 0, 0,
                   cv::INTER_NEAREST);
        current_esr_output.copyTo(esr_output_shrunken_scaled, out_mask);

//        current_esr_output.copyTo(esr_output_shrunken_scaled);
    }

    fprintf(stderr, "decensor: Combining processed image with original...\n");
    cv::resize(esr_output_shrunken_scaled, processed_region_esr, inimage.size(), 0, 0,
               cv::INTER_CUBIC);
    outimage = inimage.clone();
    processed_region_esr.copyTo(outimage, card_mask);

    if (det_box) {
        drawSemiTransparentMask(outimage, card_mask, 0.3f);
    }

    // Handle Alpha channel if original image had one
    if (original_channels == 4) {
        // Split the original BGRA image
        std::vector<cv::Mat> original_channels_split(4);
        cv::split(inimage, original_channels_split);
        cv::Mat alpha_channel = original_channels_split[3]; // The alpha channel

        // Convert the output BGR image to BGRA
        cv::cvtColor(outimage, outimage, cv::COLOR_BGR2BGRA);

        // Copy the original alpha channel to the output BGRA image's alpha channel
        std::vector<cv::Mat> output_channels_split(4);
        cv::split(outimage, output_channels_split);
        alpha_channel.copyTo(output_channels_split[3]);
        cv::merge(output_channels_split, outimage);
    }

    fprintf(stderr, "decensor: Processing complete.\n");
    return 0; // Success
}
