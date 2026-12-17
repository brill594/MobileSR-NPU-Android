# MobileSR-NPU-Android

[English](README.md)

超分辨率是指将低质量压缩图片恢复成高分辨率图片的过程，用更常见的讲法就是放大图片并降噪。  
**MobileSR-NPU-Android** 基于 [tumuyan/RealSR-NCNN-Android](https://github.com/tumuyan/RealSR-NCNN-Android) 进行深度引擎重构与算法现代化升级，面向新一代移动端芯片提供 **默认 NPU 加速（高通骁龙 QNN HTP / Google Tensor NNAPI）**、**Vulkan FP16 异步分块**、**推理引擎常驻（`-D`）** 与 **2023–2026 现代移动端超分算法**。

### 核心特性（v1.13.2）

- ✅ **默认开启 NPU 加速（仅限高通骁龙 & Google Tensor）**：
  - **高通骁龙**（Hexagon v68–v81，已在骁龙 8 Elite Gen 5 / SM8850 上实测）：内置 MNN 3.6.2 QNN 插件与 QAIRT 2.42 运行时，默认通过 **Qualcomm QNN HTP NPU** 加速；
  - **Google Tensor**（Pixel 6–10+）：默认通过 **Android NNAPI** 加速；
  - **联发科 / Exynos / 麒麟等其他 SoC**：自动关闭 NPU，无缝回退 OpenCL / Vulkan GPU；
  - 内置 warmup 校验与回退链，遇到 NPU 暂不支持的算子自动无崩溃回退 GPU。
- ✅ **Vulkan 异步计算与精细化 Tile 分块**：升级 NCNN `20260113`，合并每 tile 的上传/计算/回读命令缓冲，叠加 `std::async` CPU/GPU 行级重叠、16 像素对齐双轴均衡分块（规避 Adreno 重模型 TDR）、持久化 `VkAllocator`、`PipelineCache` 与 ARM82 NEON / OpenCV SIMD 优化。
- ✅ **推理引擎常驻（`-D` Daemon 模式）**：`realsr-ncnn` 与 `mnnsr-ncnn` 均支持常驻守护模式并接入 GUI，跨图片复用已加载模型与已编译的 QNN / Vulkan 上下文，连续出图耗时最高降低 **11×**。
- ✅ **算法全面现代化**：
  - **移除 2020 年前旧算法**：移除 `Waifu2x`（2015）、`SRMD`（2018）、`Anime4K`（2019）；
  - **引入 5 大现代移动端超分算法（8 个 QNN 兼容 `.mnn` 模型）**：`PLKSR-Rep`（2026 NTIRE 竞赛冠军）、`SPAN`（2024）、`APISR`（2024，x2/x4）、`QuickSRNet`（2023，含 FP16 与对称 **INT8 量化版**）、`Real-PLKSR`（2024+，x2/x4）；
  - **保留 2021+ 主流算法**：`Real-ESRGAN`、`Real-CUGAN` 以及传统插值 `Resize` / `ImageMagick`。
- ✅ 完全本地离线运行，支持单图预览导出、批量处理与命令行调用。

### 骁龙 8 Elite Gen 5（16GB）实测数据

测试输入：`640×480` → `2560×1920`（4 倍超分）

| 模型 | 推理引擎 / 实际后端 | 推理耗时 | 常驻 Daemon（`-D`）端到端 |
|---|---|---:|---:|
| **QuickSRNet-Large-x4 (INT8 / FP16)** | MNN-SR / **QNN HTP NPU (v81)** | **0.08s / 0.09s**（比 GPU 快 **5×+**） | **0.257s** |
| **SPAN-NomosUni-x4** | MNN-SR / **QNN HTP NPU (v81)** | **0.18s**（比 GPU 快 **2.78×**） | **0.452s** |
| **APISR-RRDB-x4** | MNN-SR / **QNN HTP NPU (v81)** | **0.34s** | **0.511s** |
| **PLKSR-Rep-x4** | MNN-SR / OpenCL GPU（自动回退） | `1.58s` | — |
| **Real-ESRGANv3-anime** | RealSR / Vulkan FP16 Async | **0.36s**（原版 `0.46s`） | **0.470s**（原版 `1.241s`） |
| **Real-ESRGAN（32MB 重模型）** | RealSR / Vulkan FP16 | **13.43s**（原版 `16.28s`，**-17.5%**） | — |

### 下载地址

[GitHub Release](https://github.com/brill594/MobileSR-NPU-Android/releases)

### 仓库结构

1. `RealSR-NCNN-Android-CLI` 包含 `MNN-SR`、`RealSR`、`RealCUGAN`、`Resize` 共 4 个命令行模块及共享硬件/分块策略头文件 `common/hardware_utils.hpp`，可在安卓设备 Termux 或 GUI 中调用：
   - `mnnsr-ncnn`：运行 `.mnn` 模型，默认 `-b -1`（骁龙 QNN HTP NPU / Tensor NNAPI → OpenCL → Vulkan → CPU），支持 `-D` 常驻模式。
   - `realsr-ncnn`：运行 NCNN 格式 Real-ESRGAN / RealSR 模型，支持 Vulkan FP16 异步合批与 `-D` 常驻模式。
   - `realcugan-ncnn`：运行 NCNN 格式 Real-CUGAN 模型。
   - `resize-ncnn`：支持 `nearest`、`bilinear`、`bicubic`、`avir`、`lancir` 经典插值与自动缩小算法 `de-nearest`。
2. `RealSR-NCNN-Android-GUI` 编译安卓图形界面 APK，封装 CLI 常驻守护进程与设备 NPU/GPU 状态识别。
3. `Resize-CLI` 独立的经典插值命令行示例工程。

## 如何使用 RealSR-NCNN-Android-GUI

支持两种选择文件的方式：

1. 从其他应用（比如图库）分享一个或多个图片到本应用
2. 在本应用中，点击`选图`选择图片

支持两种操作方式:

1. 点击`放大`（视图片大小和设备性能需要等待不同时间——毕竟原项目是使用电脑显卡运行的）- 查看放大效果是否满意，如果满意点击`导出`保存到相册。也可以在运行前切换使用的模型。切换模型后无需重新选择图片。运行过程中点击右上角进度可以终止运行；运行过程中切换模型并点击运行，或者直接输入命令并回车，可以终止上次任务并开始执行新的任务。
2. 直接在输入框内输入命令完成调用(可以输入help查看更多信息)

应用依赖于vulkan API，所以对设备有如下要求（几年前游戏《光遇》上架时，很多人已经对vulkan有所了解了吧？）：

1. 使用了比较新的SOC。经过实际测试，骁龙853（GPU Adreno510）可以处理较小的图片
2. 系统支持vulkan。（Google在Android7.0中增加了vulkan的集成，但是您的设备厂商不一定提供了这项支持）

![](ScreenshotCHS.jpg)

## 为 RealSR-NCNN-Android-GUI 增加更多mnn模型

✨ ver 1.11 或者更高版本支持  [mnn](https://github.com/alibaba/MNN)  模型。 ver 1.12 可以通过`-c`参数或者模型文件名来指定模型的色彩空间（支持单通道模型、支持使用单通道模型输出真·彩色图片，原理见 [LLSR](https://github.com/tumuyan/LLSR?tab=readme-ov-file#%E5%AE%9E%E9%AA%8C)）。
转换模型的方法可以参考 https://mnn-docs.readthedocs.io/en/latest/tools/convert.html 模型转换工具能够将其他格式的模型（如：ONNX, TFLITE, TorchScript, Tensorflow等）转换为MNN模型

1. （首先确认你已经安装了Python环境）`pip install mnn`
2. （举例转换onnx模型到mnn格式）直接输入命令 `MNNConvert -f ONNX  --modelFile "{onnx_path}" --MNNModel "{mnn_path}"  --bizCode biz --fp16  --info  --detectSparseSpeedUp`
3. 修改mnn模型文件名，使包含缩放倍率信息，如：`4xabcdefg.mnn`或者`abc-x4-def.mnn`或者者`abc_4x_def.mnn`，并复制mnn模型到设置的自定义模型目录中。如果文件名包含关键字`Grayscale` `Gray2YCbCr` `Gray2YUV` `YCbCr` `YUV`则应用相应的色彩空间。

## 在线/脚本快速转换 mnn 模型
1. 你可以通过如下网址在线转换mnn模型。输入pth/onnx模型文件，点击按钮并等待即可得到mnn文件。下载转换好的mnn模型并复制到自定义模型目录中即可。  
https://huggingface.co/spaces/tumuyan2/model2mnn
2. 这个仓库同时也提供了Windows版本的bat，这需要一些Python的使用经验。简单讲打包下载仓库文件，在python环境中安装必要的依赖，然后打开`pth2onnx.bat`并拖入pth文件即可转换pth到onnx，同理可以用`onnx2mnn.bat`转换onnx到mnn。

## 为 RealSR-NCNN-Android-GUI 增加更多ncnn模型

RealSR-NCNN-Android-GUI 在 ver 1.7.6 以上的版本可以自动加载自定义模型。
你可以从 https://huggingface.co/tumuyan2/realsr-models 下载更多模型：

1. 在文件管理器里新建一个目录
2. 在App的设置中，自定义模型路径的选项里填入刚才新建目录的路径，点击保存
3. 下载模型并复制到刚才新建的目录里
4. 返回App，可以看到下拉菜单增加了新的模型

![目录结构](Screenshot_models.jpg)

你自己也可以把pth格式的ESRGAN模型转换为本应用可用的ncnn模型。

1. 从 [OpenModelDB](https://openmodeldb.info/) 下载模型

2. 下载  [cupscale](https://github.com/n00mkrad/cupscale) 并解压

3. 打开 CupscaleData\bin\pth2ncnn, 用 pth2ncnn.exe 转换 pth 文件为 ncnn 模型文件

4. 重命名文件，举例：
   
   ```
   models-Real-ESRGAN-AnimeSharp  // 目录需要用 models- 开头
   ├─x4.bin                       // 模型名称为 x[n], n 是放大倍率
   ├─x4.param
   ```
   
   另一种转换模型的方式可以转换更多种类的模型，但是更加复杂

5. 从 [OpenModelDB](https://openmodeldb.info/) 下载模型

6. 下载 [chaiNNer](https://chainner.app/) 并安装（这需要很好的网络）

7. 打开 chaiNNer，链接节点或者使用我提供的已经链接好的工程 https://github.com/tumuyan/RealSR-NCNN-Android/raw/main/chainner-pth2ncnn.chn

8. 把模型拖到最左侧的节点上，点击运行按钮，等待 chaiNNer 转换模型为 ncnn 模型。需要注意的是，并非每一个模型都能够转换为ncnn模型。

9. 重命名文件（与上一种方式相同）。如果使用了我提供的工程文件，无需此步骤。

实际上只要你使用过 chaiNNer ，就会被 chaiNNer 的强大所吸引 —— 一方面是他支持了太多的模型（当然不是、也不可能是所有的优秀模型）和传统图像的处理方法，链接节点就像堆积木一样实现各种各样的功能。

![](chainner-pth2ncnn.png)

## 如何编译 RealSR-NCNN-Android-GUI

从 github release 页面下载 `assets.zip` , 其中包含了模型和CLI程序, 解压并放置到如下路径, 然后使用 Android Studio 进行编译。
当前版本的下载连接为 https://github.com/tumuyan/RealSR-NCNN-Android/releases/download/1.11.1/assets.zip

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

## 局限

这是一个非常简易的工具，在灵活和强大的同时，存在如下缺陷（并且没有计划去完善）：

### 关于批量处理

1. 可以通过打开相册-选择多个图片-分享-realsr来加载多个图片，不能在应用内选多个图片
2. 加载多个图片后，只能预览1个图片，不会显示图片列表，也无法切换显示不同图片
3. 处理结束后不会预览处理结果，会直接保存到相册
4. Magick（包含右上方快捷菜单）不支持多图处理

### 关于gif动图

1. 仅当打开1张动图时，才能以动图的方式进行处理；否则只能处理1帧
2. 无法预览动图
3. 处理结束后不会预览处理结果，会直接保存到相册
4. Magick（包含右上方快捷菜单）不支持动图处理

## 感谢

### 原始超分辨率项目

- https://github.com/tumuyan/RealSR-NCNN-Android（上游 Android GUI & CLI 工程）
- https://github.com/xinntao/Real-ESRGAN
- https://github.com/bilibili/ailab/tree/main/Real-CUGAN
- **PLKSR / Real-PLKSR / PLKSR-Rep**（NTIRE 2026 Mobile SR）
- **SPAN**（[hongyuanyu/SPAN](https://github.com/hongyuanyu/SPAN)）
- **APISR**（[Kiteretsu77/APISR](https://github.com/Kiteretsu77/APISR)）
- **QuickSRNet**（Qualcomm AI Hub）

### ncnn项目以及模型

大部分C代码都来自nihui。由于Android直接编译比较困难，必须对项目目录做调整，因此破坏了原有Git。  

- https://github.com/nihui/realsr-ncnn-vulkan 
- https://github.com/nihui/srmd-ncnn-vulkan
- https://github.com/nihui/waifu2x-ncnn-vulkan
- https://github.com/nihui/realcugan-ncnn-vulkan
- https://github.com/TianZerL/Anime4KCPP

## 使用的其他开源项目

- [https://github.com/Tencent/ncnn](https://github.com/Tencent/ncnn)  for fast neural network inference on ALL PLATFORMS
- [https://github.com/alibaba/MNN](https://github.com/alibaba/MNN) A lightweight deep learning framework, battle-tested by business-critical use cases in Alibaba.  
- [https://github.com/nothings/stb](https://github.com/nothings/stb)  for decoding and encoding image on Linux / MacOS
- [https://github.com/tronkko/dirent](https://github.com/tronkko/dirent)  for listing files in directory on Windows
- [https://github.com/webmproject/libwebp](https://github.com/webmproject/libwebp) for encoding and decoding Webp images on ALL PLATFORMS
- [https://github.com/avaneev/avir](https://github.com/avaneev/avir) AVIR image resizing algorithm designed by Aleksey Vaneev
- [https://github.com/ImageMagick/ImageMagick6](https://github.com/ImageMagick/ImageMagick6) Use ImageMagick® to resize/convert images.
- [https://github.com/MolotovCherry/Android-ImageMagick7](https://github.com/MolotovCherry/Android-ImageMagick7) I also have use this fork [https://github.com/Miseryset/Android-ImageMagick7](https://github.com/Miseryset/Android-ImageMagick7)

## 使用的其他模型

- Real-ESRGAN 模型 [Nomos8kSC](https://github.com/Phhofm/models/tree/main/4xNomos8kSC), 由 Phhofm 训练的一个适合处理相片的模型.
- Real-ESRGAN 模型 [MoeSR](https://github.com/TeamMoeAI/MoeSR/releases/download/v1.0.0/MoeSR.models.RealESRGAN.7z) , 由luoyily训练的一个适合处理动漫图片的模型.