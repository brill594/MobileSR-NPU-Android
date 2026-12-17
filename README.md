# MobileSR-NPU-Android

[中文说明](README_CHS.md)

**MobileSR-NPU-Android** is an on-device Android image super-resolution application (evolved from [tumuyan/RealSR-NCNN-Android](https://github.com/tumuyan/RealSR-NCNN-Android)), supporting **Qualcomm Snapdragon QNN HTP NPU** & **Google Tensor NNAPI** acceleration, optimized **Vulkan FP16 async tiling**, **resident daemon inference (`-D`)**, and modern 2021–2026 mobile SR architectures.  
All processing runs 100% locally on your device without collecting any private information.  
Download: GitHub [Releases](https://github.com/brill594/MobileSR-NPU-Android/releases)

### Highlights (v1.13.2)

- **Default NPU Acceleration (Snapdragon & Google Tensor only)**:
  - **Qualcomm Snapdragon** (Hexagon v68–v81, verified on Snapdragon 8 Elite Gen 5 / SM8850): automatically uses **Qualcomm QNN HTP NPU** via bundled MNN 3.6.2 QNN backend & QAIRT 2.42 runtime.
  - **Google Tensor** (Pixel 6–10+): automatically uses **Android NNAPI**.
  - **Other SoCs** (MediaTek, Exynos, Kirin, etc.): NPU is automatically disabled and falls back cleanly to OpenCL / Vulkan GPU.
  - Built-in warmup check guarantees crash-free fallback to GPU for any model/op unsupported by NPU.
- **Vulkan Async Compute & Fine-grained Tiling**:
  - Upgraded to **NCNN `20260113`**; merged per-tile upload/compute/download submissions to minimize GPU sync stalls and added `std::async` CPU/GPU row overlap.
  - Adaptive 16-pixel aligned balanced tiling based on GPU architecture (Adreno 8xx/7xx/6xx, Mali), heap budget, RAM, model size, and scale (avoiding Adreno heavy-model TDR).
  - Persistent `VkAllocator`, `PipelineCache`, ARM82 NEON output conversion, and OpenCV SIMD channel swapping.
- **Resident Inference Engine (`-D` Daemon Mode)**:
  - Both `realsr-ncnn` and `mnnsr-ncnn` support resident daemon mode (`-D`), integrated into the Android GUI to keep loaded models and compiled QNN/Vulkan pipelines warm across runs.
- **Modernized Algorithm Lineup**:
  - **Added 5 modern mobile SR algorithms (8 QNN-friendly `.mnn` models)**: `PLKSR-Rep` (2026 NTIRE Mobile SR #1), `SPAN` (2024), `APISR` (2024, x2/x4), `QuickSRNet` (2023, FP16 & symmetric INT8), and `Real-PLKSR` (2024+, x2/x4).
  - **Retained post-2020 algorithms**: `Real-ESRGAN` (2021+), `Real-CUGAN` (2022), plus classical `Resize` & `ImageMagick`.
  - **Removed pre-2020 legacy algorithms**: `Waifu2x` (2015), `SRMD` (2018), `Anime4K` (2019).

### Benchmark on Snapdragon 8 Elite Gen 5 (16GB RAM)

Input: `640×480` → `2560×1920` (x4)

| Model | Engine / Backend | Inference | Resident Daemon (`-D`) End-to-End |
|---|---|---:|---:|
| **QuickSRNet-Large-x4 (INT8 / FP16)** | MNN-SR / **QNN HTP NPU (v81)** | **0.08s / 0.09s** (**5×+ faster than GPU**) | **0.257s** |
| **SPAN-NomosUni-x4** | MNN-SR / **QNN HTP NPU (v81)** | **0.18s** (**2.78× faster than GPU**) | **0.452s** |
| **APISR-RRDB-x4** | MNN-SR / **QNN HTP NPU (v81)** | **0.34s** | **0.511s** |
| **PLKSR-Rep-x4** | MNN-SR / OpenCL GPU (auto-fallback) | `1.58s` | — |
| **Real-ESRGANv3-anime** | RealSR / Vulkan FP16 Async | **0.36s** (baseline `0.46s`) | **0.470s** (baseline `1.241s`) |
| **Real-ESRGAN (32MB heavy)** | RealSR / Vulkan FP16 | **13.43s** (baseline `16.28s`, **-17.5%**) | — |

### Repository Structure

1. `RealSR-NCNN-Android-CLI` builds command-line executables for Android (`arm64-v8a`, usable in Termux or via the GUI). It contains 4 active modules (`MNN-SR`, `RealSR`, `RealCUGAN`, `Resize`) plus shared hardware/tiling utilities (`common/hardware_utils.hpp`):
   - `mnnsr-ncnn`: runs `.mnn` models with default smart auto backend (`-b -1`: Snapdragon QNN HTP NPU / Tensor NNAPI → OpenCL → Vulkan → CPU) and `-D` resident daemon mode.
   - `realsr-ncnn`: runs Real-ESRGAN / RealSR NCNN models with Vulkan FP16 async batching and `-D` resident daemon mode.
   - `realcugan-ncnn`: runs Real-CUGAN NCNN models with Vulkan FP16 optimizations.
   - `resize-ncnn`: classical interpolation (`nearest`, `bilinear`, `bicubic`, `avir`, `lancir`).
2. `RealSR-NCNN-Android-GUI` builds the Android APK that wraps the CLI binaries with resident daemon management and hardware-aware NPU/GPU presets.
3. `Resize-CLI` is a standalone classical resize CLI demo.

### How to use RealSR-NCNN-Android-GUI

Two ways of selecting files:

1. Share one or more images from other apps (e.g. Gallery) to this app
2. In this app, click `Select Image` to select an image

Two ways of running:

1. chose a model, click the `Run` button and wait some time. The photo view will show the result when the program finish its work. If you like the result, you could click the `Save` button.  
2. input shell command and enter. (You can input `help` and get more info)

input & output
![](Screenshot.jpg)

### Add more models to RealSR-NCNN-Android-GUI

RealSR-NCNN-Android-GUI could load extra models from sdcard automatily in ver 1.7.6. You could download more models from https://huggingface.co/tumuyan2/realsr-models .

1. Make a directory in sdcard.
2. Input the directory path to `Path for custom models (RealSR/ESRGAN/Waifu2x)` and save.
3. Download and copy models to the directory you make.
4. Return the main activity, then you could select the new models.

![](Screenshot_models.jpg)

### Convert models to mnn format

✨ ver 1.11 support [mnn](https://github.com/alibaba/MNN) models. MNN could support more models than ncnn. ver 1.12 could use `-c` param or model file name to config the color space.
refer to https://mnn-docs.readthedocs.io/en/latest/tools/convert.html , you could convert ONNX, TFLITE, TorchScript, Tensorflow models to mnn format.

1. `pip install mnn`
2. (for example, convert onnx to mnn) `MNNConvert -f ONNX  --modelFile "{onnx_path}" --MNNModel "{mnn_path}"  --bizCode biz --fp16  --info  --detectSparseSpeedUp`
3. modify mnn model filename, contains scale info just like`4xabcdefg.mnn` `abc-x4-def.mnn` or `abc_4x_def.mnn`, copy to your custom model folder. If the filename contains `Grayscale` `Gray2YCbCr` `Gray2YUV` `YCbCr` `YUV`, the App will apply these color space.

### Convert pth models to ncnn format by yourself

Also you could convert ESRGAN pth models by yourself.

1. Download ESRGAN pytorch models from [OpenModelDB](https://openmodeldb.info/) and unzip it to somewhere.

2. Download [cupscale](https://github.com/n00mkrad/cupscale) and unzip it in your PC.

3. Convert pytorch models to ncnn. Open CupscaleData\bin\pth2ncnn, use pth2ncnn.exe to convert pth files to ncnn file.

4. Rename models, just like this:
   
   ```
   models-Real-ESRGAN-AnimeSharp  // directory should have a suffix of models-Real- or models-ESRGAN-
   ├─x4.bin                       // models name as x[n], n is scale
   ├─x4.param
   ```
* This tool can only convert ESRGAN models, not Real-ESRGAN models. If there are Real-ESRGAN models with perfect effect that need to be converted, I can help you convert them manually.

Another way to convert models:

1. Download the model from [OpenModelDB](https://openmodeldb.info/).
2. Download and install [chaiNNer](https://chainner.app/) (this requires a good internet connection).
3. Open chaiNNer, link the nodes, or use the project I provided: https://github.com/tumuyan/RealSR-NCNN-Android/raw/main/chainner-pth2ncnn.chn
4. Drag the model onto the leftmost node, click the run button, and wait. Note that not every model can be converted to an ncnn model.
5. Rename the file (same as the previous method). If you used the project file I provided, this step is unnecessary.

![](chainner-pth2ncnn.png)

## How to build RealSR-NCNN-Android-GUI

Build `RealSR-NCNN-Android-CLI` by yourself or download `assets.zip` from github release page, the zip file contains models & ELF files. Unzip and put them to this folder, then build it with Android Studio. 
The direct download link for current version: https://github.com/tumuyan/RealSR-NCNN-Android/releases/download/1.11.1/assets.zip

```
RealSR-NCNN-Android-GUI\app\src\main\assets\
└─realsr
    │  colors.xml
    │  delegates.xml
    │  libc++_shared.so
    │  libMNN.so
    │  libMNN_Backend_QNN.so
    │  libMNN_CL.so
    │  libMNN_Vulkan.so
    │  libQnnHtp.so / libQnnHtpPrepare.so / libQnnSystem.so
    │  libQnnHtpV{68,69,73,75,79,81}{Stub,Skel}.so
    │  libncnn.so
    │  magick
    │  mnnsr-ncnn
    │  realcugan-ncnn
    │  realsr-ncnn
    │  resize-ncnn
    │
    ├─models-MNN
    │      PLKSR-Rep-x4.mnn
    │      SPAN-NomosUni-x4.mnn
    │      APISR-RRDB-x2.mnn / APISR-RRDB-x4.mnn
    │      QuickSRNet-Large-x4.mnn / QuickSRNet-Large-x4-INT8.mnn
    │      Real-PLKSR-x2.mnn / Real-PLKSR-x4.mnn
    │
    ├─models-Real-ESRGAN / models-Real-ESRGAN-anime / ...
    └─models-nose / models-pro / models-se
```

## Limitations

This is a very simple tool, flexible and powerful, has the following shortcomings (and there are no plans for improvement):

### About Batch Processing

1. You can load multiple images by opening the album, selecting multiple pictures, sharing, and choosing realsr, but you cannot select multiple images within the app.
2. After loading multiple images, only one image can be previewed; there is no image list.
3. After processing, the results will not be previewed and will be saved directly to the album.
4. Magick (including the quick menu in the top right corner) does not support batch processing.

### About GIF Animation

1. Processing can only be done in GIF animation mode when one GIF is opened; otherwise, only one frame can be processed.
2. GIFs cannot be previewed.
3. After processing is complete, the results will not be previewed and will be saved directly to the album.
4. Magick (including the quick menu in the top right corner) does not support GIF processing.

## Acknowledgement

### original super-resolution projects

- https://github.com/tumuyan/RealSR-NCNN-Android (upstream Android GUI & CLI integration)
- https://github.com/xinntao/Real-ESRGAN
- https://github.com/bilibili/ailab/tree/main/Real-CUGAN
- **PLKSR / Real-PLKSR / PLKSR-Rep** (NTIRE 2026 Mobile SR)
- **SPAN** ([hongyuanyu/SPAN](https://github.com/hongyuanyu/SPAN))
- **APISR** ([Kiteretsu77/APISR](https://github.com/Kiteretsu77/APISR))
- **QuickSRNet** (Qualcomm AI Hub)

### ncnn projects and models

Most of the C code is copied from Nihui, cause of the directory structure had to be adjusted, the original git was broken  

- https://github.com/nihui/realsr-ncnn-vulkan
- https://github.com/nihui/srmd-ncnn-vulkan
- https://github.com/nihui/waifu2x-ncnn-vulkan
- https://github.com/nihui/realcugan-ncnn-vulkan
- https://github.com/TianZerL/Anime4KCPP

## Others Open-Source Code Used

- [https://github.com/Tencent/ncnn](https://github.com/Tencent/ncnn)  for fast neural network inference on ALL PLATFORMS
- [https://github.com/alibaba/MNN](https://github.com/alibaba/MNN) A lightweight deep learning framework, battle-tested by business-critical use cases in Alibaba.  
- [https://github.com/nothings/stb](https://github.com/nothings/stb)  for decoding and encoding image on Linux / MacOS
- [https://github.com/tronkko/dirent](https://github.com/tronkko/dirent)  for listing files in directory on Windows
- [https://github.com/webmproject/libwebp](https://github.com/webmproject/libwebp) for encoding and decoding Webp images on ALL PLATFORMS
- [https://github.com/avaneev/avir](https://github.com/avaneev/avir) AVIR image resizing algorithm designed by Aleksey Vaneev
- [https://github.com/ImageMagick/ImageMagick6](https://github.com/ImageMagick/ImageMagick6) Use ImageMagick® to resize/convert images.
- [https://github.com/MolotovCherry/Android-ImageMagick7](https://github.com/MolotovCherry/Android-ImageMagick7)  I also have use this fork [https://github.com/Miseryset/Android-ImageMagick7](https://github.com/Miseryset/Android-ImageMagick7)

## Others packaged models

- Real-ESRGAN model [Nomos8kSC](https://github.com/Phhofm/models/tree/main/4xNomos8kSC) trained by Phhofm.  
- Real-ESRGAN model [MoeSR](https://github.com/TeamMoeAI/MoeSR/releases/download/v1.0.0/MoeSR.models.RealESRGAN.7z) trained by luoyily.