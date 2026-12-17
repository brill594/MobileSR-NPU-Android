package com.tumuyan.ncnn.realsr;

import android.app.ActivityManager;
import android.content.Context;
import android.os.Build;
import android.text.format.Formatter;

import java.io.File;
import java.util.Locale;

public class DeviceInfo {

    public static final int MNN_BACKEND_AUTO_SMART = -1;
    public static final int MNN_BACKEND_CPU = 0;
    public static final int MNN_BACKEND_OPENCL = 3;
    public static final int MNN_BACKEND_NNAPI = 5;
    public static final int MNN_BACKEND_VULKAN = 7;
    public static final int MNN_BACKEND_QNN = 16;

    public static String getSocModel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            if (Build.SOC_MODEL != null && !Build.SOC_MODEL.isEmpty() && !Build.UNKNOWN.equals(Build.SOC_MODEL)) {
                return Build.SOC_MODEL;
            }
        }
        return Build.HARDWARE != null ? Build.HARDWARE : "";
    }

    public static String getSocManufacturer() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            if (Build.SOC_MANUFACTURER != null && !Build.SOC_MANUFACTURER.isEmpty() && !Build.UNKNOWN.equals(Build.SOC_MANUFACTURER)) {
                return Build.SOC_MANUFACTURER;
            }
        }
        return "";
    }

    /**
     * Returns true ONLY for Qualcomm Snapdragon (QNN HTP) and Google Tensor (NNAPI).
     * Unsupported SoCs (MediaTek, Exynos, Kirin, etc.) return false and stay on GPU.
     */
    public static boolean isSnapdragon() {
        String mfr = getSocManufacturer().toLowerCase(Locale.ROOT);
        String soc = getSocModel().toLowerCase(Locale.ROOT);
        String hw = (Build.HARDWARE != null ? Build.HARDWARE : "").toLowerCase(Locale.ROOT);
        String board = (Build.BOARD != null ? Build.BOARD : "").toLowerCase(Locale.ROOT);
        return mfr.contains("qti") || mfr.contains("qualcomm")
                || hw.equals("qcom")
                || soc.startsWith("sm") || soc.startsWith("sdm") || soc.startsWith("qcs") || soc.startsWith("qcm")
                || board.contains("lahaina") || board.contains("taro") || board.contains("kalama")
                || board.contains("pineapple") || board.contains("sun") || board.contains("canoe");
    }

    public static boolean isGoogleTensor() {
        String mfr = getSocManufacturer().toLowerCase(Locale.ROOT);
        String soc = getSocModel().toLowerCase(Locale.ROOT);
        String hw = (Build.HARDWARE != null ? Build.HARDWARE : "").toLowerCase(Locale.ROOT);
        String board = (Build.BOARD != null ? Build.BOARD : "").toLowerCase(Locale.ROOT);
        return mfr.contains("google")
                || soc.contains("tensor")
                || board.contains("gs101") || board.contains("gs201")
                || board.contains("zuma") || board.contains("laguna")
                || hw.contains("slider") || hw.contains("oriole") || hw.contains("raven")
                || hw.contains("panther") || hw.contains("cheetah")
                || hw.contains("shiba") || hw.contains("husky")
                || hw.contains("tokay") || hw.contains("caiman") || hw.contains("komodo")
                || hw.contains("frankel") || hw.contains("mustang");
    }

    public static boolean isNpuSupported() {
        if (isSnapdragon()) {
            return new File("/vendor/lib64/libcdsprpc.so").exists()
                    || new File("/system/vendor/lib64/libcdsprpc.so").exists()
                    || getSocModel().toLowerCase(Locale.ROOT).startsWith("sm8")
                    || getSocModel().toLowerCase(Locale.ROOT).startsWith("sm7");
        }
        if (isGoogleTensor()) {
            return new File("/apex/com.android.neuralnetworks/lib64/libneuralnetworks.so").exists()
                    || new File("/system/lib64/libneuralnetworks.so").exists();
        }
        return false;
    }

    public static String getNpuStatusSummary() {
        if (isSnapdragon() && isNpuSupported()) {
            return "NPU ON (Snapdragon QNN HTP: " + getSocModel() + ")";
        }
        if (isGoogleTensor() && isNpuSupported()) {
            return "NPU ON (Google Tensor NNAPI: " + getSocModel() + ")";
        }
        return "NPU OFF (GPU Vulkan/OpenCL)";
    }

    public static String getInfo(Context context) {
        ActivityManager mActivityManager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo memoryInfo = new ActivityManager.MemoryInfo();
        mActivityManager.getMemoryInfo(memoryInfo);
        long memSize = memoryInfo.totalMem;
        String availMemStr = Formatter.formatFileSize(context, memSize);

        String socInfo = getSocModel();
        if (!Build.HARDWARE.isEmpty() && !socInfo.equalsIgnoreCase(Build.HARDWARE)) {
            socInfo = socInfo + " (" + Build.HARDWARE + ")";
        }

        return String.format("%s:\t%s, %s:\t%s, %s:\t%s, %s:\t%s, %s",
                context.getString(R.string.model), Build.MODEL,
                context.getString(R.string.system_version), Build.VERSION.RELEASE,
                context.getString(R.string.cpu_model), socInfo,
                context.getString(R.string.ram_size), availMemStr,
                getNpuStatusSummary()
        );
    }

    public static String getConfigStr(boolean cpu, int tile) {
        String str = cpu ? "CPU" : (isNpuSupported() ? "NPU/GPU" : "GPU");
        if (tile > 0)
            return str + ", tile=" + tile;
        return str + ", tile=auto";
    }
}
