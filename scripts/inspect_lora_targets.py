"""Inspect quantized linear layers and estimate LoRA parameter counts."""

from collections import Counter

from load_model import load_model, print_memory_stats

import bitsandbytes as bnb
import torch


LORA_RANK = 8

TARGET_GROUPS = {
    "Query and Value": (
        "q_proj",
        "v_proj",
    ),
    "All Attention": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ),
    "Attention and MLP": (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
}


def inspect_linear_layers(model: torch.nn.Module) -> Counter:
    """Collect quantized projection names and logical dimensions."""

    layer_counts = Counter()

    print("\n=== First Transformer Layer ===")

    for name, module in model.named_modules():
        if not isinstance(module, bnb.nn.Linear4bit):
            continue

        module_name = name.rsplit(".", 1)[-1]

        input_size = module.in_features
        output_size = module.out_features

        layer_counts[(module_name, input_size, output_size)] += 1

        if ".layers.0." in name:
            print(
                f"{name:<45} "
                f"{input_size:>6} -> {output_size:>6}"
            )

    if not layer_counts:
        raise RuntimeError("No quantized linear layers found.")

    return layer_counts


def print_layer_summary(layer_counts: Counter) -> None:
    """Display the architecture of the quantized projections."""

    print("\n=== Quantized Layer Summary ===")

    print(
        f"{'Module':<15}"
        f"{'Input':>10}"
        f"{'Output':>10}"
        f"{'Count':>10}"
    )

    print("-" * 45)

    for (name, input_size, output_size), count in sorted(
        layer_counts.items()
    ):
        print(
            f"{name:<15}"
            f"{input_size:>10,}"
            f"{output_size:>10,}"
            f"{count:>10}"
        )

    print("-" * 45)
    print(f"Total quantized layers: {sum(layer_counts.values())}")


def estimate_lora_parameters(
    layer_counts: Counter,
    target_modules: tuple[str, ...],
    rank: int,
) -> int:
    """Calculate trainable LoRA A and B matrix parameters."""

    total_parameters = 0

    for (name, input_size, output_size), count in layer_counts.items():
        if name in target_modules:
            parameters_per_layer = rank * (
                input_size + output_size
            )

            total_parameters += parameters_per_layer * count

    return total_parameters


def compare_target_groups(layer_counts: Counter) -> None:
    """Compare theoretical LoRA parameter and weight storage costs."""

    print("\n=== LoRA Configuration Comparison ===")
    print(f"LoRA rank: {LORA_RANK}")

    available_modules = {
        name for name, _, _ in layer_counts
    }

    for group_name, targets in TARGET_GROUPS.items():
        missing_modules = set(targets) - available_modules

        if missing_modules:
            raise RuntimeError(
                f"Missing target modules: {missing_modules}"
            )

        parameter_count = estimate_lora_parameters(
            layer_counts,
            targets,
            LORA_RANK,
        )

        bf16_memory = parameter_count * 2 / (1024**2)
        fp32_memory = parameter_count * 4 / (1024**2)

        print(f"\n--- {group_name} ---")
        print(f"Target modules: {', '.join(targets)}")
        print(f"Trainable parameters: {parameter_count:,}")
        print(f"BF16 adapter weights: {bf16_memory:.2f} MiB")
        print(f"FP32 adapter weights: {fp32_memory:.2f} MiB")


def main() -> None:
    """Inspect LoRA targets without creating adapters."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    model, _ = load_model()

    print_memory_stats("After Model Loading")

    print("\n=== Model Architecture ===")
    print(f"Model class: {type(model).__name__}")
    print(f"Hidden layers: {model.config.num_hidden_layers}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Intermediate size: {model.config.intermediate_size}")
    print(f"Attention heads: {model.config.num_attention_heads}")
    print(f"KV heads: {model.config.num_key_value_heads}")

    layer_counts = inspect_linear_layers(model)

    print_layer_summary(layer_counts)

    compare_target_groups(layer_counts)

    print_memory_stats("After Module Inspection")

    print("\nLoRA target inspection completed.")


if __name__ == "__main__":
    main()