"""Verify CUDA computation and GPU memory usage for QueryForge."""

import torch


MIB = 1024**2


def print_gpu_info() -> None:
    """Display GPU hardware and PyTorch information."""

    properties = torch.cuda.get_device_properties(0)

    print("\n=== GPU Information ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")
    print(f"GPU: {properties.name}")
    print(f"Compute capability: {properties.major}.{properties.minor}")
    print(f"Total VRAM: {properties.total_memory / MIB:.2f} MiB")

    bf16_supported = torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    print(f"Native BF16 support: {bf16_supported}")


def print_memory_stats() -> None:
    """Display current and peak GPU memory statistics."""

    free_memory, total_memory = torch.cuda.mem_get_info()

    print(f"Allocated: {torch.cuda.memory_allocated() / MIB:.2f} MiB")
    print(f"Reserved: {torch.cuda.memory_reserved() / MIB:.2f} MiB")
    print(f"Peak allocated: {torch.cuda.max_memory_allocated() / MIB:.2f} MiB")
    print(f"Peak reserved: {torch.cuda.max_memory_reserved() / MIB:.2f} MiB")
    print(f"Device used: {(total_memory - free_memory) / MIB:.2f} MiB")
    print(f"Device free: {free_memory / MIB:.2f} MiB")


def verify_matrix_multiplication(dtype: torch.dtype) -> None:
    """Verify matrix multiplication on the GPU."""

    torch.cuda.reset_peak_memory_stats()

    matrix_a = torch.ones((2048, 2048), device="cuda", dtype=dtype)
    matrix_b = torch.ones((2048, 2048), device="cuda", dtype=dtype)

    result = matrix_a @ matrix_b

    torch.cuda.synchronize()

    expected = torch.full_like(result, 2048)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    print(f"\n=== {dtype} Matrix Multiplication ===")
    print(f"Device: {result.device}")
    print(f"Data type: {result.dtype}")
    print(f"Result shape: {result.shape}")
    print(f"Sample value: {result[0, 0].item()}")
    print("Correctness check: PASSED")

    print_memory_stats()


def main() -> None:
    """Run GPU verification checks."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the PyTorch installation.")

    print_gpu_info()

    print("\n=== Initial GPU Memory ===")
    print_memory_stats()

    verify_matrix_multiplication(torch.float32)

    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 computation is unavailable.")

    verify_matrix_multiplication(torch.bfloat16)

    print("\n=== Final GPU Memory ===")
    print_memory_stats()

    print("\nAll GPU verification checks passed.")


if __name__ == "__main__":
    main()