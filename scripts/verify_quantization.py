"""Verify NF4 quantization and Triton GPU kernel execution."""

import bitsandbytes as bnb
import torch
import triton
import triton.language as tl
from bitsandbytes.functional import QuantState


@triton.jit
def double_kernel(input_ptr, output_ptr, size, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < size

    values = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    tl.store(output_ptr + offsets, values * 2.0, mask=mask)


def verify_quantization() -> None:
    """Test a frozen NF4 layer with BF16 computation."""

    print("\n=== NF4 Quantization Verification ===")

    layer = bnb.nn.Linear4bit(
        input_features=1024,
        output_features=1024,
        bias=False,
        compute_dtype=torch.bfloat16,
        compress_statistics=True,
        quant_type="nf4",
    )

    layer.requires_grad_(False)
    layer = layer.to("cuda")

    quant_state = getattr(layer.weight, "quant_state", None)

    if not isinstance(quant_state, QuantState):
        raise RuntimeError("Missing or invalid weight quantization state.")

    if quant_state.quant_type != "nf4":
        raise RuntimeError("NF4 quantization was not applied.")

    if not quant_state.nested:
        raise RuntimeError("Double quantization is disabled.")

    print(f"Weight device: {layer.weight.device}")
    print(f"Weight storage dtype: {layer.weight.dtype}")
    print(f"Quantization type: {quant_state.quant_type}")
    print(f"Double quantization: {quant_state.nested}")
    print(f"Compute dtype: {layer.compute_dtype}")
    print(f"Trainable weights: {layer.weight.requires_grad}")

    inputs = torch.randn(
        8,
        1024,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )

    outputs = layer(inputs)

    if outputs.shape != (8, 1024):
        raise RuntimeError("Unexpected output shape.")

    if outputs.dtype != torch.bfloat16:
        raise RuntimeError("Unexpected output dtype.")

    if not torch.isfinite(outputs).all():
        raise RuntimeError("Non-finite output values detected.")

    print(f"Input shape: {inputs.shape}")
    print(f"Output shape: {outputs.shape}")
    print(f"Output dtype: {outputs.dtype}")
    print("Forward pass: PASSED")

    loss = outputs.float().square().mean()
    loss.backward()

    if inputs.grad is None or not torch.isfinite(inputs.grad).all():
        raise RuntimeError("Input gradient verification failed.")

    if inputs.grad.abs().max().item() == 0:
        raise RuntimeError("All input gradients are zero.")

    if layer.weight.grad is not None:
        raise RuntimeError("Frozen weights received gradients.")

    print(f"Loss: {loss.item():.6f}")
    print("Backward pass: PASSED")
    print("Frozen weight verification: PASSED")


def verify_triton() -> None:
    """Compile and execute a simple Triton kernel."""

    print("\n=== Triton Kernel Verification ===")

    inputs = torch.arange(1025, device="cuda", dtype=torch.float32)
    outputs = torch.empty_like(inputs)

    block_size = 256
    grid = (triton.cdiv(inputs.numel(), block_size),)

    double_kernel[grid](
        inputs,
        outputs,
        inputs.numel(),
        BLOCK_SIZE=block_size,
    )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        outputs,
        inputs * 2,
        rtol=0,
        atol=0,
    )

    print(f"Input sample: {inputs[:5].tolist()}")
    print(f"Output sample: {outputs[:5].tolist()}")
    print("Triton kernel execution: PASSED")


def main() -> None:
    """Run quantization and GPU kernel checks."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is unavailable.")

    torch.manual_seed(42)

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    verify_quantization()
    verify_triton()

    print("\nAll quantization and kernel checks passed.")


if __name__ == "__main__":
    main()
