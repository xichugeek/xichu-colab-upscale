# xichu-colab-upscale v1.0.0

在一个 Google Colab T4 实例里批量执行 Real-ESRGAN 4× 超分，同时输出同尺寸的传统 Bicubic 对照。工具会校验上传输入、官方模型和回传 ZIP 的 SHA-256，并在退出时释放本次实例。账号算力余额与运行实例数写入回执。

## 开始运行

安装 [XichuColab](https://github.com/xichugeek/XichuColab)，完成 Google 授权，并确认账号有可用算力、活跃实例为 0。使用装有 XichuColab 的 Python 3.11 或更新版本。准备一个包含 JPEG、PNG 或 WebP 的平铺目录，选择空的输出目录。输入有效图像经 EXIF 方向校正后统一转 RGB。请先确认这些照片可以上传到自己的 Colab 会话。

```powershell
.\run_upscale.ps1 -InputDir .\photos -OutputDir .\dry-run -VerifyOnly
.\run_upscale.ps1 -InputDir .\photos -OutputDir .\upscaled -Tile 512
```

如果当前 Python 环境没有 XichuColab，在命令中追加 `-Python '<你的 XichuColab 虚拟环境>/Scripts/python.exe'`，或将该解释器设置为 `XICHUCOLAB_PYTHON`。也可以直接运行脚本。

```powershell
python upscale_on_colab.py --input-dir ./photos --output-dir ./upscaled --machine T4 --tile 512
```

`--verify-only` 只读取输入文件名、类型后缀、大小和哈希，生成本地清单，使用 0 CU。正式运行会实际解码图片并产生 Colab 费用。若显存紧张，可在新的运行中将 tile 改为 256 或 128，每个分块额外读取边界附近最多 24 像素作为上下文。输出仍是宽和高各 4 倍。分块降低 GPU 推理显存需求，本机和云端仍需为完整图片及输出留出内存和磁盘空间。

典型输出有 `*_realesrgan_4x.png`、`*_bicubic_4x.png`、`upscale_results.zip`、`gpu_batch.json` 和 `upscale_colab_receipt.json`。检查 `status: pass`、`session_released: true` 和 `active_count: 0`。停机最多重试三次。断网或强制退出后，可在 XichuColab 面板用回执里的会话名检查并终止实例。CU 按前后余额差报告，结算刷新可能有延迟。显存峰值使用 PyTorch allocated MiB，涵盖推理张量占用。单张耗时从输入张量分块推理到回到 CPU，包括 CUDA 同步。

回传先使用 XichuColab 文件接口。若该接口无法取回完整压缩包，脚本会从同一实例按块读取 ZIP，核对完整字节数和 SHA-256 后再解包。

## 对照与评估

对照工具使用本机的 Pillow 和 NumPy，支持同画幅展示和输入尺度的 400% 取样。需要对应的高清参考 `<输入文件名去掉扩展名>_gt.png`，或提供本期格式的 `samples_manifest.json` 与其中指定的文件。PSNR 和 SSIM 仅针对尺寸相同、逐像素对齐的参考图。

```powershell
python -m pip install Pillow numpy
python make_compare_grid.py --input-dir ./photos --gt-dir ./reference --results-dir ./upscaled --output-dir ./comparisons
```

Real-ESRGAN 可使边缘和纹理看起来更清晰，也可能重建出与原图不同的纹路。彻底丢失的细字、刻度和人脸细节无法从放大图确认。对档案、鉴定、身份或有精确字迹要求的照片保留原件，并标注增强副本。PSNR 和 SSIM 衡量与参考的相似度，观感需要另看局部对照。套件采用 MIT，依赖和模型的来源见 `THIRD_PARTY_NOTICES.txt`。
