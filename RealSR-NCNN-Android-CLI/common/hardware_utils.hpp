// Shared hardware detection, NPU eligibility, and fine-grained tile size policy
// Supports Qualcomm Snapdragon (QNN HTP), Google Tensor (NNAPI), and Vulkan/OpenCL GPUs.

#ifndef REALSR_COMMON_HARDWARE_UTILS_HPP
#define REALSR_COMMON_HARDWARE_UTILS_HPP

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#ifdef __ANDROID__
#include <sys/system_properties.h>
#include <unistd.h>
#endif

namespace realsr_hw {

enum class SocVendor {
    QUALCOMM_SNAPDRAGON = 0,
    GOOGLE_TENSOR = 1,
    MEDIATEK = 2,
    SAMSUNG_EXYNOS = 3,
    HISILICON_KIRIN = 4,
    OTHER = 5
};

enum class NpuBackendKind {
    NONE = 0,
    QUALCOMM_QNN_HTP = 1,
    ANDROID_NNAPI = 2
};

struct DeviceHardwareInfo {
    SocVendor vendor = SocVendor::OTHER;
    NpuBackendKind preferred_npu = NpuBackendKind::NONE;
    std::string soc_manufacturer;
    std::string soc_model;
    std::string board_platform;
    std::string hardware;
    int hexagon_arch = 0; // e.g., 68 (SM8350), 69, 73, 75, 79, 81 (SM8850)
    int total_ram_mb = 4096;
    int avail_ram_mb = 2048;
    bool npu_supported = false;
};

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string get_android_prop(const char* key) {
#ifdef __ANDROID__
    char value[PROP_VALUE_MAX] = {0};
    int len = __system_property_get(key, value);
    if (len > 0) {
        return std::string(value, static_cast<size_t>(len));
    }
#else
    (void)key;
#endif
    return std::string();
}

inline void query_system_ram_mb(int& total_mb, int& avail_mb) {
    total_mb = 4096;
    avail_mb = 2048;
#if defined(__linux__) || defined(__ANDROID__)
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo.is_open()) {
        std::string line;
        long long total_kb = 0;
        long long avail_kb = 0;
        long long free_kb = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                sscanf(line.c_str(), "MemTotal:%lld kB", &total_kb);
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                sscanf(line.c_str(), "MemAvailable:%lld kB", &avail_kb);
            } else if (line.rfind("MemFree:", 0) == 0) {
                sscanf(line.c_str(), "MemFree:%lld kB", &free_kb);
            }
        }
        if (total_kb > 0) total_mb = static_cast<int>(total_kb / 1024);
        if (avail_kb > 0) avail_mb = static_cast<int>(avail_kb / 1024);
        else if (free_kb > 0) avail_mb = static_cast<int>(free_kb / 1024);
    }
#endif
}

inline int detect_hexagon_arch(const std::string& soc_model_raw, const std::string& platform_raw) {
    const std::string m = to_lower_copy(soc_model_raw);
    const std::string p = to_lower_copy(platform_raw);

    if (m.find("sm8850") != std::string::npos || p.find("canoe") != std::string::npos) return 81;
    if (m.find("sm8750") != std::string::npos || p.find("sun") != std::string::npos) return 79;
    if (m.find("sm8650") != std::string::npos || p.find("pineapple") != std::string::npos) return 75;
    if (m.find("sm8550") != std::string::npos || m.find("sm8635") != std::string::npos ||
        m.find("sm7675") != std::string::npos || p.find("kalama") != std::string::npos ||
        p.find("cliffs") != std::string::npos) return 73;
    if (m.find("sm8450") != std::string::npos || m.find("sm8475") != std::string::npos ||
        p.find("taro") != std::string::npos || p.find("cape") != std::string::npos) return 69;
    if (m.find("sm8350") != std::string::npos || m.find("sm7325") != std::string::npos ||
        m.find("sm7450") != std::string::npos || m.find("sm7475") != std::string::npos ||
        p.find("lahaina") != std::string::npos || p.find("yupik") != std::string::npos) return 68;
    if (m.find("sm8250") != std::string::npos || p.find("kona") != std::string::npos) return 66;
    return 0;
}

inline bool file_exists_readable(const char* path) {
    FILE* fp = fopen(path, "rb");
    if (fp) {
        fclose(fp);
        return true;
    }
    return false;
}

inline DeviceHardwareInfo detect_device_hardware() {
    DeviceHardwareInfo info;
    query_system_ram_mb(info.total_ram_mb, info.avail_ram_mb);

#ifdef __ANDROID__
    info.soc_manufacturer = get_android_prop("ro.soc.manufacturer");
    info.soc_model = get_android_prop("ro.soc.model");
    info.board_platform = get_android_prop("ro.board.platform");
    info.hardware = get_android_prop("ro.hardware");

    const std::string mfr = to_lower_copy(info.soc_manufacturer);
    const std::string model = to_lower_copy(info.soc_model);
    const std::string plat = to_lower_copy(info.board_platform);
    const std::string hw = to_lower_copy(info.hardware);

    // 1. Qualcomm Snapdragon detection
    const bool is_qcom =
        (mfr.find("qti") != std::string::npos) ||
        (mfr.find("qualcomm") != std::string::npos) ||
        (hw == "qcom") ||
        (model.rfind("sm", 0) == 0) ||
        (model.rfind("sdm", 0) == 0) ||
        (model.rfind("qcs", 0) == 0) ||
        (model.rfind("qcm", 0) == 0) ||
        (plat.find("lahaina") != std::string::npos) ||
        (plat.find("taro") != std::string::npos) ||
        (plat.find("kalama") != std::string::npos) ||
        (plat.find("pineapple") != std::string::npos) ||
        (plat.find("sun") != std::string::npos) ||
        (plat.find("canoe") != std::string::npos);

    // 2. Google Tensor detection (Pixel 6/7/8/9/10+)
    const bool is_tensor =
        (mfr.find("google") != std::string::npos) ||
        (model.find("tensor") != std::string::npos) ||
        (plat.find("gs101") != std::string::npos) ||
        (plat.find("gs201") != std::string::npos) ||
        (plat.find("zuma") != std::string::npos) ||
        (plat.find("laguna") != std::string::npos) ||
        (hw.find("slider") != std::string::npos) ||
        (hw.find("oriole") != std::string::npos) ||
        (hw.find("raven") != std::string::npos) ||
        (hw.find("panther") != std::string::npos) ||
        (hw.find("cheetah") != std::string::npos) ||
        (hw.find("shiba") != std::string::npos) ||
        (hw.find("husky") != std::string::npos) ||
        (hw.find("tokay") != std::string::npos) ||
        (hw.find("caiman") != std::string::npos) ||
        (hw.find("komodo") != std::string::npos) ||
        (hw.find("frankel") != std::string::npos) ||
        (hw.find("mustang") != std::string::npos);

    if (is_qcom) {
        info.vendor = SocVendor::QUALCOMM_SNAPDRAGON;
        info.hexagon_arch = detect_hexagon_arch(info.soc_model, info.board_platform);
        const bool has_cdsp = file_exists_readable("/vendor/lib64/libcdsprpc.so") ||
                              file_exists_readable("/system/vendor/lib64/libcdsprpc.so");
        if (info.hexagon_arch >= 68 || has_cdsp) {
            info.npu_supported = true;
            info.preferred_npu = NpuBackendKind::QUALCOMM_QNN_HTP;
        }
    } else if (is_tensor) {
        info.vendor = SocVendor::GOOGLE_TENSOR;
        const bool has_nnapi = file_exists_readable("/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so") ||
                               file_exists_readable("/system/lib64/libneuralnetworks.so");
        if (has_nnapi) {
            info.npu_supported = true;
            info.preferred_npu = NpuBackendKind::ANDROID_NNAPI;
        }
    } else if (mfr.find("mediatek") != std::string::npos || mfr.find("mtk") != std::string::npos ||
               model.rfind("mt", 0) == 0 || plat.rfind("mt", 0) == 0) {
        info.vendor = SocVendor::MEDIATEK;
        info.npu_supported = false;
    } else if (mfr.find("samsung") != std::string::npos || model.find("exynos") != std::string::npos ||
               plat.find("exynos") != std::string::npos || plat.find("s5e") != std::string::npos) {
        info.vendor = SocVendor::SAMSUNG_EXYNOS;
        info.npu_supported = false;
    } else if (mfr.find("hisilicon") != std::string::npos || model.find("kirin") != std::string::npos) {
        info.vendor = SocVendor::HISILICON_KIRIN;
        info.npu_supported = false;
    }
#endif
    return info;
}

inline const char* soc_vendor_name(SocVendor v) {
    switch (v) {
        case SocVendor::QUALCOMM_SNAPDRAGON: return "Qualcomm Snapdragon";
        case SocVendor::GOOGLE_TENSOR:       return "Google Tensor";
        case SocVendor::MEDIATEK:            return "MediaTek";
        case SocVendor::SAMSUNG_EXYNOS:      return "Samsung Exynos";
        case SocVendor::HISILICON_KIRIN:     return "HiSilicon Kirin";
        default:                             return "Other";
    }
}

inline int align_up(int value, int alignment) {
    if (alignment <= 1) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

// Parse Adreno series number (e.g., "Adreno (TM) 840" -> 840, "Adreno (TM) 660" -> 660)
inline int parse_adreno_gen(const char* gpu_name) {
    if (!gpu_name) return 0;
    const char* p = strstr(gpu_name, "Adreno");
    if (!p) return 0;
    while (*p && !std::isdigit(static_cast<unsigned char>(*p))) ++p;
    return *p ? atoi(p) : 0;
}

// Fine-grained Vulkan NCNN base tile size selector considering:
// - GPU heap budget (MB)
// - GPU architecture (Adreno 8xx/7xx/6xx, Mali Immortalis/G7xx, desktop)
// - Model weight size (MB) & scale factor (2x/3x/4x)
// - Concurrent GPU job count
inline int select_ncnn_tile_size(uint32_t heap_budget_mb,
                                 const char* gpu_name,
                                 double model_size_mb,
                                 int scale,
                                 int jobs_on_gpu = 1,
                                 bool is_lightweight_arch = false) {
    uint32_t eff_budget = heap_budget_mb / static_cast<uint32_t>(std::max(1, jobs_on_gpu));
    int adreno_id = parse_adreno_gen(gpu_name);
    bool is_adreno = (adreno_id > 0) || (gpu_name && strstr(gpu_name, "Adreno") != nullptr);
    bool is_flagship_adreno = (adreno_id >= 730); // Adreno 730/740/750/830/840+
    bool is_high_adreno = (adreno_id >= 650 && adreno_id < 730); // Adreno 650/660 (865/888)
    bool is_mali = (gpu_name && (strstr(gpu_name, "Mali") != nullptr || strstr(gpu_name, "Immortalis") != nullptr));

    // Model complexity tier: 0 = compact (<8MB), 1 = medium (8-20MB), 2 = heavy (>20MB)
    int model_tier = 1;
    if (is_lightweight_arch || model_size_mb <= 8.0) {
        model_tier = 0;
    } else if (model_size_mb > 20.0) {
        model_tier = 2;
    }

    int base_tile = 128;
    if (eff_budget >= 6000) {
        // 12GB-24GB flagship devices (e.g., 8eGen5 16GB heap_budget ~10578MB)
        if (is_flagship_adreno || (!is_adreno && !is_mali)) {
            if (model_tier == 0)      base_tile = (scale <= 2) ? 640 : 512;
            else if (model_tier == 1) base_tile = (scale <= 2) ? 448 : 352;
            else                      base_tile = (scale <= 2) ? 288 : (is_adreno ? 192 : 320);
        } else if (is_high_adreno) {
            if (model_tier == 0)      base_tile = (scale <= 2) ? 512 : 400;
            else if (model_tier == 1) base_tile = (scale <= 2) ? 352 : 256;
            else                      base_tile = (scale <= 2) ? 256 : 208;
        } else {
            if (model_tier == 0)      base_tile = (scale <= 2) ? 512 : 400;
            else if (model_tier == 1) base_tile = (scale <= 2) ? 384 : 320;
            else                      base_tile = (scale <= 2) ? 320 : 256;
        }
    } else if (eff_budget >= 3200) {
        // 8GB-12GB high-end devices (e.g., Snapdragon 888)
        if (model_tier == 0)      base_tile = (scale <= 2) ? 448 : 384;
        else if (model_tier == 1) base_tile = (scale <= 2) ? 320 : 256;
        else                      base_tile = is_adreno ? 224 : 256;
    } else if (eff_budget >= 1800) {
        if (model_tier == 0)      base_tile = 256;
        else if (model_tier == 1) base_tile = 192;
        else                      base_tile = is_adreno ? 144 : 160;
    } else if (eff_budget >= 800) {
        if (model_tier == 0)      base_tile = 160;
        else if (model_tier == 1) base_tile = 128;
        else                      base_tile = 96;
    } else if (eff_budget >= 300) {
        base_tile = (model_tier == 0) ? 96 : 64;
    } else {
        base_tile = 32;
    }

    return std::max(32, align_up(base_tile, 16));
}

// Compute balanced per-axis tile sizes for a specific image to avoid tiny edge slivers
// and maximize GPU ALU utilization with 16-pixel alignment.
inline void compute_balanced_tile_xy(int img_w, int img_h, int base_tile, bool allow_dynamic_xy,
                                     int& out_tile_x, int& out_tile_y) {
    if (!allow_dynamic_xy || base_tile <= 0) {
        out_tile_x = base_tile;
        out_tile_y = base_tile;
        return;
    }

    auto balance_axis = [](int dim, int max_tile) -> int {
        if (dim <= max_tile) {
            // Whole axis fits in 1 tile!
            return std::max(32, dim);
        }
        // If dim barely exceeds max_tile (<= 8% over), avoid splitting into 2 tiles
        // unless max_tile is already huge.
        if (dim <= max_tile + std::min(32, max_tile / 12)) {
            return dim;
        }
        int n_tiles = (dim + max_tile - 1) / max_tile;
        int balanced = (dim + n_tiles - 1) / n_tiles;
        balanced = align_up(balanced, 16);
        return std::max(32, std::min(balanced, max_tile));
    };

    out_tile_x = balance_axis(img_w, base_tile);
    out_tile_y = balance_axis(img_h, base_tile);
}

// Fine-grained MNN-SR tile size selector considering backend (NPU vs GPU vs CPU),
// system RAM, model size (MB), and scale.
inline int select_mnn_tile_size(int total_ram_mb,
                                int avail_ram_mb,
                                double model_size_mb,
                                int scale,
                                bool is_npu,
                                bool is_cpu) {
    const int eff_ram = std::max(avail_ram_mb, total_ram_mb / 2);

    if (is_npu) {
        // NPU (QNN HTP / NNAPI) performs best with 64-aligned tiles that fit cleanly in HTP VTCM/SRAM
        // while amortizing per-invocation DSP RPC overhead.
        if (model_size_mb <= 5.0) {
            return (eff_ram >= 4096) ? 256 : 192;
        } else if (model_size_mb <= 18.0) {
            if (eff_ram >= 6000) return (scale <= 2) ? 256 : 192;
            return 128;
        } else {
            return (eff_ram >= 6000) ? 160 : 128;
        }
    }

    if (is_cpu) {
        if (model_size_mb <= 5.0) return 256;
        if (model_size_mb <= 15.0) return 160;
        return 128;
    }

    // GPU (OpenCL / Vulkan)
    if (eff_ram >= 6000) {
        if (model_size_mb <= 5.0)       return (scale <= 2) ? 384 : 320;
        else if (model_size_mb <= 16.0) return (scale <= 2) ? 320 : 256;
        else if (model_size_mb <= 28.0) return (scale <= 2) ? 256 : 192;
        else                            return 160;
    } else if (eff_ram >= 3000) {
        if (model_size_mb <= 5.0)       return 256;
        else if (model_size_mb <= 16.0) return 192;
        else                            return 128;
    } else {
        if (model_size_mb <= 5.0)       return 192;
        else if (model_size_mb <= 16.0) return 128;
        else                            return 96;
    }
}

} // namespace realsr_hw

#endif // REALSR_COMMON_HARDWARE_UTILS_HPP
