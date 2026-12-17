// MNNSR_H implemented with MNN library

#ifndef MNNSR_H
#define MNNSR_H

#include <string>

#include <opencv2/opencv.hpp>

#include <chrono>
#include "MNN/Tensor.hpp"
#include "MNN/Interpreter.hpp"
#include "MNN/ImageProcess.hpp"
#include "utils.hpp"
#include "mnn_utils.hpp"
#include "dcp.h"

using namespace std::chrono;

class MNNSR {
public:
    MNNSR(int color_type, int decensor_mode);

    ~MNNSR();

#if _WIN32
    int load(const std::wstring& modelpath, bool cachemodel, const bool nchw = true);
#else

    int load(const std::string &modelpath, bool cachemodel, const bool nchw = true);

#endif

    int process(const cv::Mat &inimage, cv::Mat &outimage, const cv::Mat &mask = cv::Mat());

    int decensor(const cv::Mat &inimage, cv::Mat &outimage, const bool det_box = false);

    cv::Mat TensorToCvMat(void);

public:
    int scale;
    ColorType color;
    int model_channel = 3;
    uint tilesize;
    uint prepadding;

    float *input_buffer = nullptr;
    float *output_buffer = nullptr;
    MNNForwardType backend_type = MNN_FORWARD_OPENCL;
    bool auto_backend = false; // true = Smart Auto (NPU on Snapdragon/Tensor, GPU otherwise)
    std::string runtime_dir = "."; // Directory containing libMNN_Backend_QNN.so & QNN HTP libs
    MNNForwardType active_backend = MNN_FORWARD_CPU;
    DCP *dcp = nullptr;


private:
    bool try_create_session(const std::string& modelpath, MNNForwardType target_backend,
                            bool cachemodel, bool nchw);
    void release_session_resources();

    MNN::Interpreter *interpreter = nullptr;
    MNN::Session *session = nullptr;
    MNN::Tensor *interpreter_input = nullptr;
    MNN::Tensor *interpreter_output = nullptr;
    MNN::Tensor *input_tensor = nullptr;
    MNN::Tensor *output_tensor = nullptr;
    std::shared_ptr<MNN::CV::ImageProcess> pretreat_ = nullptr;
    const float meanVals_[3] = {0, 0, 0};
    const float normVals_[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
    bool cachemodel = false;
    int decensor_mode = -1;

    // Reusable buffers to avoid per-tile memory allocation churn
    cv::Mat padded_tile_buf_;
    cv::Mat output_tile_buf_;

    bool scale_checked = false; // Flag to check scale only once
    float interp_scale = 1.0f;  // Interpolation factor to match target scale
};

#endif // MNNSR_H
