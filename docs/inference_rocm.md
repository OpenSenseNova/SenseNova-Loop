# Run SenseNova-Loop-9B on AMD ROCm

English | [简体中文](inference_rocm_CN.md)

This guide runs text generation and image question answering with the released SenseNova-Loop-9B GGUF on Linux. The reference setup uses one AMD Radeon AI PRO R9700 (gfx1201), ROCm 10.1.0 and the llama.cpp HIP backend. Set up the AMD GPU driver and Docker on the host. On a multi-GPU host, pass the selected GPU's render node in place of `/dev/dri`. [AMD Docker setup and GPU selection](https://rocm.docs.amd.com/en/docs-10.1.0/install/docker-containers.html) · [ROCm GPU compatibility](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html)

## Start the AMD ROCm development container

```bash
mkdir -p loop-rocm-workspace
cd loop-rocm-workspace

docker pull rocm/dev-ubuntu-24.04:10.1.0-full
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
  --mount type=bind,source="$PWD",target=/workspace --workdir /workspace \
  rocm/dev-ubuntu-24.04:10.1.0-full
```

Run the remaining commands inside the same container shell. [AMD ROCm image tags](https://hub.docker.com/r/rocm/dev-ubuntu-24.04/tags)

## Build llama.cpp with HIP

Loop GGUF uses the `sensenova_loop` architecture. Build the revision validated by the model card. [Loop GGUF compatibility](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF#compatibility) · [llama.cpp support PR](https://github.com/ggml-org/llama.cpp/pull/32588)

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

Check that llama.cpp lists your AMD GPU as a ROCm device.

```bash
build-rocm/bin/llama-cli --list-devices
```

## Generate text

Download the Q4_K_M GGUF (5.82 GB) and check its SHA-256.

```bash
MODEL_DIR=./models
MODEL_FILE=SenseNova-Loop-9B-Q4_K_M.gguf
MODEL_URL=https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/resolve/921744aac9f0f2d4b55908b2e06def8056236867
mkdir -p "$MODEL_DIR"

curl -fL --retry 3 "$MODEL_URL/$MODEL_FILE" -o "$MODEL_DIR/$MODEL_FILE"
printf '%s  %s\n' e3b64397ee6f0280004e7c7842df6a49135bdd1497c8bf13b1cf8aaa35fd7e80 "$MODEL_DIR/$MODEL_FILE" \
  | sha256sum -c
```

Run the text example with a 4,096-token context window. The expected answer is `91`.

```bash
build-rocm/bin/llama-cli \
  -m "$MODEL_DIR/$MODEL_FILE" -ngl 99 -sm none -fa auto -c 4096 \
  --log-verbosity 4 --reasoning off --single-turn --simple-io --temp 0 --seed 42 -n 48 \
  -p "What is 13 times 7? Reply with just the number." \
  2>loop-text-runtime.log
```

## Ask about an image

Download the F16 projector (0.92 GB). Set `IMAGE` to a local image file.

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

The two commands configure 4,096-token and 8,192-token windows for these examples. Their runtime logs report model offload and timing for the actual input and output tokens.
