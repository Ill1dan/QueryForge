# Changelog

All notable changes to QueryForge are documented in this file.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-17

### Added

- Initial QueryForge project architecture and development roadmap.
- Reproducible Windows development environment with pinned
  Python dependencies.
- Project-local dependency, model and compilation caches.
- GPU verification for CUDA, FP32 and BF16 computation.
- Training library compatibility verification.
- NF4 quantization and Triton kernel verification.
- Pinned Qwen3-14B checkpoint download and structural validation.
- Model architecture and tokenizer inspection.
- Offline 4-bit model loading.
- Zero-shot Text-to-SQL generation.
- LoRA target module inspection and parameter estimation.
- Rank-8 attention-based QLoRA adapter initialization.
- Response-only supervised loss masking.
- Forward and backward propagation verification.
- AdamW 8-bit optimizer update verification.
- Gradient accumulation and sequence-length stress tests.
- Post-training SQL generation verification.
- GPU and system memory measurements.
- Model feasibility report and reproduction instructions.
- Project metadata and version configuration.

### Verified

- Qwen3-14B inference and QLoRA training on an NVIDIA
  RTX 4070 SUPER with 12 GB of VRAM.
- 10,485,760 trainable parameters across 160 adapted projections.
- 0.0710% trainable parameter ratio.
- Training at 512 and 1,024 active tokens.
- Gradient accumulation with an effective batch size of 16.
- Successful transition from training to inference.
- Stable retained GPU allocation across short training experiments.
- Clean virtual environment reproduction on the development host.

### Known Limitations

- Hardware feasibility experiments use synthetic examples.
- Spider dataset preparation and evaluation remain pending.
- Extended training stability remains unverified.
- The 1,024-token configuration has limited GPU memory headroom.
- PyTorch attention is used because of an xFormers compatibility
  issue with the installed PyTorch build.
- Adapter persistence and reloading remain pending.
- The local Gradio application remains under development.