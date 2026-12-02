# 在 AMD ROCm 上运行 SenseNova-Loop-9B

[English](inference_rocm.md) | 简体中文

本指南在 Linux 上使用正式版 SenseNova-Loop-9B GGUF 运行文本生成和图像问答。参考配置为单张 AMD Radeon AI PRO R9700（gfx1201）、ROCm 10.1.0 和 llama.cpp HIP 后端。请先在主机上安装 AMD GPU 驱动和 Docker。多卡主机可以将 `/dev/dri` 替换为目标 GPU 的渲染设备节点。 [AMD Docker 配置与选卡文档](https://rocm.docs.amd.com/en/docs-10.1.0/install/docker-containers.html) · [ROCm GPU 兼容信息](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html)

## 启动 AMD ROCm 开发容器

```bash
mkdir -p loop-rocm-workspace
cd loop-rocm-workspace

docker pull rocm/dev-ubuntu-24.04:10.1.0-full
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --mount type=bind,source="$PWD",target=/workspace --workdir /workspace \
  rocm/dev-ubuntu-24.04:10.1.0-full
```

后续命令都在同一个容器 Shell 中运行。 [AMD ROCm 镜像标签](https://hub.docker.com/r/rocm/dev-ubuntu-24.04/tags)

## 编译 llama.cpp HIP 版本

Loop GGUF 使用 `sensenova_loop` 架构。以下命令编译模型卡验证过的版本。 [Loop GGUF 兼容说明](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF#compatibility) · [llama.cpp 支持 PR](https://github.com/ggml-org/llama.cpp/pull/32588)

```bash
apt-get update
apt-get install -y --no-install-recommends cmake ninja-build
```

```bash
LLAMA_CPP_REV=2683845da0871e81a689fd8609a2c0458f5b5777
ARCHIVE="/tmp/llama.cpp-$LLAMA_CPP_REV.tar.gz"
curl -fL --retry 3 "https://codeload.github.com/blueswhen/llama.cpp/tar.gz/$LLAMA_CPP_REV" \
  -o "$ARCHIVE"
mkdir -p llama.cpp
tar -xzf "$ARCHIVE" --strip-components=1 -C llama.cpp
```

```bash
export HIP_PATH=/opt/rocm
export HIPCXX=/opt/rocm/lib/llvm/bin/clang
cmake -S llama.cpp -B build-rocm -G Ninja \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build build-rocm --parallel "${BUILD_JOBS:-8}" --target llama-cli llama-mtmd-cli
```

确认 llama.cpp 能列出 AMD GPU，并识别为 ROCm 设备。

```bash
build-rocm/bin/llama-cli --list-devices
```

## 生成文本

下载 Q4_K_M GGUF（5.82 GB）并检查 SHA-256。

```bash
MODEL_DIR=./models
MODEL_FILE=SenseNova-Loop-9B-Q4_K_M.gguf
MODEL_URL=https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/resolve/921744aac9f0f2d4b55908b2e06def8056236867
mkdir -p "$MODEL_DIR"

curl -fL --retry 3 "$MODEL_URL/$MODEL_FILE" -o "$MODEL_DIR/$MODEL_FILE"
printf '%s  %s\n' e3b64397ee6f0280004e7c7842df6a49135bdd1497c8bf13b1cf8aaa35fd7e80 "$MODEL_DIR/$MODEL_FILE" \
  | sha256sum -c
```

以 4,096 token 的上下文窗口运行文字示例。预期答案为 `91`。

```bash
build-rocm/bin/llama-cli \
  -m "$MODEL_DIR/$MODEL_FILE" -ngl 99 -sm none -fa auto -c 4096 \
  --log-verbosity 4 --reasoning off --single-turn --simple-io --temp 0 --seed 42 -n 48 \
  -p "What is 13 times 7? Reply with just the number." \
  2>loop-text-runtime.log
```

## 看图问答

下载 F16 图像投影文件（0.92 GB），将 `IMAGE` 设为本地图片路径。

```bash
PROJECTOR=mmproj-SenseNova-Loop-9B-F16.gguf
curl -fL --retry 3 "$MODEL_URL/$PROJECTOR" -o "$MODEL_DIR/$PROJECTOR"
printf '%s  %s\n' 1bb6afd085020f555b3dca73b6d2139f3a7b28455228b0f07285d0f0ebc61481 "$MODEL_DIR/$PROJECTOR" \
  | sha256sum -c
```

```bash
IMAGE=./image.png
build-rocm/bin/llama-mtmd-cli \
  -m "$MODEL_DIR/$MODEL_FILE" --mmproj "$MODEL_DIR/$PROJECTOR" --image "$IMAGE" \
  -ngl 99 -sm none -fa auto -c 8192 --log-verbosity 4 --temp 0 --seed 42 -n 96 \
  -p "Describe this image in one sentence." \
  2>loop-vision-runtime.log
```

两个示例分别配置了 4,096 和 8,192 token 的上下文窗口。各自的运行日志会报告模型卸载情况，以及实际输入与输出 token 的计时。
