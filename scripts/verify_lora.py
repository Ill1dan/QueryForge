"""Initialize QLoRA adapters and verify trainable parameters."""

import os
from collections import Counter

from load_model import MIB, load_model, print_memory_stats
from inspect_lora_targets import LORA_RANK, TARGET_GROUPS

from unsloth import FastLanguageModel

import torch
from peft import PeftModel
from transformers import PreTrainedModel


LORA_ALPHA = 16
LORA_DROPOUT = 0.0
RANDOM_SEED = 42

TARGET_MODULES = TARGET_GROUPS["All Attention"]

EXPECTED_TRAINABLE_PARAMETERS = 10_485_760


def attach_lora(model: PreTrainedModel) -> PeftModel:
    """Attach rank-8 LoRA adapters to attention projections."""

    adapted_model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=list(TARGET_MODULES),
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing=True,
        random_state=RANDOM_SEED,
        use_rslora=False,
        init_lora_weights=True,
    )

    return adapted_model


def verify_trainable_parameters(model: PeftModel) -> None:
    """Verify adapter placement, parameter counts and freezing."""

    trainable_count = 0
    adapter_bytes = 0

    dtype_counts = Counter()
    projection_counts = Counter()

    unexpected_trainable = []
    frozen_adapters = []
    incorrect_devices = []

    adapter_locations = set()
    sample_parameters = []

    for name, parameter in model.named_parameters():
        is_adapter = ".lora_A." in name or ".lora_B." in name

        if is_adapter and not parameter.requires_grad:
            frozen_adapters.append(name)

        if not parameter.requires_grad:
            continue

        if not is_adapter:
            unexpected_trainable.append(name)
            continue

        if parameter.device != torch.device("cuda:0"):
            incorrect_devices.append(name)

        trainable_count += parameter.numel()
        adapter_bytes += parameter.numel() * parameter.element_size()

        dtype_counts[str(parameter.dtype)] += parameter.numel()

        projection_path = name.split(".lora_")[0]
        projection_name = projection_path.rsplit(".", 1)[-1]

        adapter_locations.add(projection_path)
        projection_counts[projection_name] += 1

        if len(sample_parameters) < 8:
            sample_parameters.append(
                (name, tuple(parameter.shape), parameter.dtype)
            )

    print("\n=== Sample Trainable Parameters ===")

    for name, shape, dtype in sample_parameters:
        print(f"{name}")
        print(f"  Shape: {shape}")
        print(f"  Dtype: {dtype}")

    print("\n=== Adapter Coverage ===")

    for name, count in sorted(projection_counts.items()):
        print(f"{name:<15} {count} trainable tensors")

    print(f"Adapted projections: {len(adapter_locations)}")

    print("\n=== Trainable Parameter Statistics ===")
    print(f"Expected parameters: {EXPECTED_TRAINABLE_PARAMETERS:,}")
    print(f"Actual parameters: {trainable_count:,}")
    print(f"Adapter storage: {adapter_bytes / MIB:.2f} MiB")

    print("\n=== Adapter Precision ===")

    for dtype, count in dtype_counts.items():
        print(f"{dtype}: {count:,} parameters")

    print("\n=== Parameter Freezing ===")
    print(f"Unexpected trainable parameters: {len(unexpected_trainable)}")
    print(f"Frozen adapter tensors: {len(frozen_adapters)}")
    print(f"Incorrect adapter devices: {len(incorrect_devices)}")

    if unexpected_trainable:
        raise RuntimeError(
            f"Unexpected trainable weights: {unexpected_trainable[:5]}"
        )

    if frozen_adapters:
        raise RuntimeError(
            f"Frozen adapters detected: {frozen_adapters[:5]}"
        )

    if incorrect_devices:
        raise RuntimeError(
            f"Adapters outside GPU 0: {incorrect_devices[:5]}"
        )

    if trainable_count != EXPECTED_TRAINABLE_PARAMETERS:
        raise RuntimeError("Trainable parameter count mismatch.")

    expected_layers = model.config.num_hidden_layers

    expected_locations = {
        f"{layer}.self_attn.{target}"
        for layer in range(expected_layers)
        for target in TARGET_MODULES
    }

    actual_locations = {
        path.rsplit(".layers.", 1)[-1]
        for path in adapter_locations
    }

    if actual_locations != expected_locations:
        raise RuntimeError("Unexpected LoRA adapter placement.")

    expected_counts = {
        target: expected_layers * 2
        for target in TARGET_MODULES
    }

    if dict(projection_counts) != expected_counts:
        raise RuntimeError("Unexpected LoRA tensor counts.")

    print("\nTrainable parameter verification: PASSED")
    print("Base parameter freezing: PASSED")
    print("Adapter placement verification: PASSED")


def main() -> None:
    """Run the QLoRA adapter initialization experiment."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    int8_setting = os.getenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT")

    if int8_setting != "0":
        raise RuntimeError("Automatic INT8 conversion must be disabled.")

    base_model, _ = load_model()

    print_memory_stats("Before LoRA Initialization")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    initial_memory = torch.cuda.memory_allocated()

    model = attach_lora(base_model)

    torch.cuda.synchronize()

    final_memory = torch.cuda.memory_allocated()
    peak_memory = torch.cuda.max_memory_allocated()

    print_memory_stats("After LoRA Initialization")

    print("\n=== LoRA Configuration ===")
    print(f"Rank: {LORA_RANK}")
    print(f"Alpha: {LORA_ALPHA}")
    print(f"Dropout: {LORA_DROPOUT}")
    print(f"Target modules: {TARGET_MODULES}")
    print(f"Gradient checkpointing: {model.is_gradient_checkpointing}")
    print(f"Automatic INT8 conversion setting: {int8_setting}")

    print("\n=== PEFT Parameter Summary ===")
    model.print_trainable_parameters()

    verify_trainable_parameters(model)

    print("\n=== LoRA Memory Overhead ===")
    print(
        f"Additional allocated memory: "
        f"{(final_memory - initial_memory) / MIB:.2f} MiB"
    )
    print(
        f"Additional peak allocation: "
        f"{(peak_memory - initial_memory) / MIB:.2f} MiB"
    )

    print("\nQLoRA adapter initialization checks passed.")


if __name__ == "__main__":
    main()
