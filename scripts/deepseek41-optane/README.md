# DeepSeek V4.1 Flash 1214 on Optane

This Linux user service runs the seven-shard [Q2_K-Fast model](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/main/Q2_K-Fast) on a Radeon AI PRO R9700 (ROCm0) and a GeForce RTX 5060 Ti 16 GB (CUDA0). It serves one sequence at a time on `127.0.0.1:8080`. The OpenAI-compatible model name is `DeepSeek-V4.1-Flash-1214`.

| Setting | Value |
|---|---|
| Context shared by input and output | 262,144 tokens |
| Batch / microbatch | 4,096 / 1,024 tokens |
| Device expert cache | 14,720 MiB |
| Host expert cache including page padding | 94 GiB (96,256 MiB budget) |
| Prompt cache | 2 GiB (2,048 MiB) |
| Context checkpoints | Up to 4 per slot, none before 16,384 tokens |

## Build and install

Put the seven GGUF shards under `/mnt/optane/DeepSeek-V4.1-Flash-1214/Q2_K-Fast/`. The filesystem must support direct I/O. The launcher uses Python 3, nvidia-smi and the AMD DRM memory counters. Run the following in the repository root with the workstation's ROCm and CUDA toolchains installed.

```sh
cmake -S . -B build-optane -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGPU_TARGETS=gfx1201 \
    -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.1/lib/llvm/bin/clang++ \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a \
    -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
    -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BLAS=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-optane -j 10 --target llama-server ggml-hip ggml-cuda
scripts/deepseek41-optane/install.sh build-optane
```

The installer copies the server, shared libraries, launcher and routing profile into `~/.local/opt/llama-deepseek41/` and registers a user unit. It leaves the service stopped. Stop the service before reinstalling.

```sh
systemctl --user start llama-deepseek41
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
journalctl --user -u llama-deepseek41 -n 40
systemctl --user stop llama-deepseek41
```

Startup waits for the expert preload and a successful health check. Follow the journal from another terminal to watch progress. For a nonblocking start use `systemctl --user start --no-block llama-deepseek41`.

## Memory and scheduling

The 94 GiB of pinned host memory is only the expert tier. Allow room for the rest of the model, runtime, checkpoints, prompt cache and desktop. The unit caps its cgroup at 102 GiB and disables swap for that group. The launcher checks free resources before starting and stops the server on low system memory, excessive swap use or AMD VRAM pressure. Check the journal for the measured limits if a start fails. Startup requires at least 108 GiB of available RAM, 14,500 MiB free on CUDA0, no more than 2,800 MiB in use on ROCm0 and 300 MiB of free swap when swap is configured.

Setting `LLAMA_DSV41_OPTANE=1` opts into this model layout. The launcher also sets `LLAMA_MOE_CACHE_DIRECT_IO=1` and points `LLAMA_MOE_CACHE_PRELOAD` at `experts.txt`. The profile starts with a count followed by ranked rows of layer, expert and initial usage score. It contains all 384 experts for each of the 37 cached layers, ranked from a mix of workloads. The last three layers keep their routed experts on CUDA0.

Eligible 4,096-token batches in the first 16,384 positions group four microbatches by layer to reuse each expert upload. Other prompt batches use the ordinary microbatch path. The launcher passes `--min-checkpoint-depth 16384`, so checkpoints do not split prompt batches in this range. Past 16,384 tokens a checkpoint can split the final batch into smaller pieces. A conversation shorter than 16,384 tokens has no checkpoints, so an edit to its earlier history reprocesses the prompt from the start. Prompt routes guide host retention. During single-token generation, seven late layers borrow scratch space for extra device slots. The scheduler can run resident experts while it transfers missing ones. The scratch slots are discarded on return to prefill.

The context setting is a capacity limit. Prompt processing speed, checkpoint size and memory pressure depend on the actual sequence length.
