"""Verify QueryForge training library imports and installed versions."""

from importlib.metadata import version

from unsloth import FastLanguageModel

import torch
import triton
import bitsandbytes as bnb

from accelerate import Accelerator
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def print_package_versions() -> None:
    """Display installed training package versions."""

    packages = [
        "torch",
        "torchvision",
        "numpy",
        "unsloth",
        "unsloth_zoo",
        "transformers",
        "tokenizers",
        "datasets",
        "peft",
        "trl",
        "accelerate",
        "bitsandbytes",
        "triton-windows",
        "safetensors",
        "xformers",
    ]

    print("\n=== Installed Package Versions ===")

    for package in packages:
        print(f"{package:<20} {version(package)}")


def verify_training_apis() -> None:
    """Verify that required training APIs are available."""

    apis = [
        FastLanguageModel,
        AutoTokenizer,
        BitsAndBytesConfig,
        Dataset,
        load_dataset,
        LoraConfig,
        PeftModel,
        SFTConfig,
        SFTTrainer,
        Accelerator,
        bnb.nn.Linear4bit,
        triton.jit,
        load_file,
    ]

    print("\n=== Training API Verification ===")

    for api in apis:
        print(f"{api.__name__:<25} AVAILABLE")


def main() -> None:
    """Run training stack import checks."""

    print_package_versions()
    verify_training_apis()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable after training library imports.")

    print("\n=== GPU Verification ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA build: {torch.version.cuda}")
    print(
        "Native BF16 support:",
        torch.cuda.is_bf16_supported(including_emulation=False),
    )

    print("\nAll training library import checks passed.")


if __name__ == "__main__":
    main()