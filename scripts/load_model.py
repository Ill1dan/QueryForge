"""Load the quantized Qwen3 model and verify GPU memory usage."""

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

os.environ["HF_HUB_OFFLINE"] = "1"

from unsloth import FastLanguageModel

import bitsandbytes as bnb
import psutil
import torch
from bitsandbytes.functional import QuantState
from huggingface_hub import snapshot_download

from download_model import (
    MODEL_ALLOW_PATTERNS,
    MODEL_ID,
    MODEL_REVISION,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM


MIB = 1024**2

DEFAULT_SEQUENCE_LENGTH = 512

MAX_SEQUENCE_LENGTH = int(
    os.getenv(
        "QUERYFORGE_MAX_SEQUENCE_LENGTH",
        str(DEFAULT_SEQUENCE_LENGTH),
    )
)

if MAX_SEQUENCE_LENGTH <= 0:
    raise ValueError("Maximum sequence length must be positive.")


def print_memory_stats(stage: str) -> None:
    """Display GPU memory and current process RAM usage."""

    torch.cuda.synchronize()

    free_memory, total_memory = torch.cuda.mem_get_info()
    process = psutil.Process()

    print(f"\n=== {stage} ===")
    print(f"Allocated: {torch.cuda.memory_allocated() / MIB:.2f} MiB")
    print(f"Reserved: {torch.cuda.memory_reserved() / MIB:.2f} MiB")
    print(f"Peak allocated: {torch.cuda.max_memory_allocated() / MIB:.2f} MiB")
    print(f"Peak reserved: {torch.cuda.max_memory_reserved() / MIB:.2f} MiB")
    print(f"Device used: {(total_memory - free_memory) / MIB:.2f} MiB")
    print(f"Device free: {free_memory / MIB:.2f} MiB")

    memory_info = process.memory_info()

    print(f"Process PID: {process.pid}")
    print(f"Process RAM: {memory_info.rss / MIB:.2f} MiB")

    peak_working_set = getattr(memory_info, "peak_wset", None)

    if peak_working_set is not None:
        print(
            f"Peak process RAM: "
            f"{peak_working_set / MIB:.2f} MiB"
        )


def get_model_path() -> Path:
    """Locate the pinned checkpoint in the local Hugging Face cache."""

    snapshot_path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=MODEL_ALLOW_PATTERNS,
        local_files_only=True,
    )

    return Path(snapshot_path)


def load_model() -> tuple["Qwen3ForCausalLM", "PreTrainedTokenizerBase"]:
    """Load Qwen3 with 4-bit quantization on GPU 0."""

    model_path = get_model_path()

    print(f"\nModel: {MODEL_ID}")
    print(f"Revision: {MODEL_REVISION}")
    print(f"Local path: {model_path}")
    print(f"Maximum sequence length: {MAX_SEQUENCE_LENGTH}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_path),
        max_seq_length=MAX_SEQUENCE_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        device_map={"": 0},
        local_files_only=True,
        use_exact_model_name=True,
    )

    return model, tokenizer


def verify_model(model: "Qwen3ForCausalLM") -> None:
    """Verify GPU placement and runtime quantization."""

    parameter_devices = {
        str(parameter.device)
        for parameter in model.parameters()
    }

    quantized_layers = [
        module
        for module in model.modules()
        if isinstance(module, bnb.nn.Linear4bit)
    ]

    print("\n=== Model Verification ===")
    print(f"Model class: {type(model).__name__}")
    print(f"Model type: {model.config.model_type}")
    print(f"Hidden layers: {model.config.num_hidden_layers}")
    print(f"Hidden size: {model.config.hidden_size}")
    print(f"Parameter devices: {parameter_devices}")
    print(f"Device map: {getattr(model, 'hf_device_map', None)}")
    print(f"4-bit linear layers: {len(quantized_layers)}")

    if parameter_devices != {"cuda:0"}:
        raise RuntimeError("Some model parameters are outside GPU 0.")

    if not quantized_layers:
        raise RuntimeError("No 4-bit linear layers were found.")

    for layer in quantized_layers:
        state = getattr(layer.weight, "quant_state", None)

        if not isinstance(state, QuantState):
            raise RuntimeError("Missing or invalid quantization state.")

        if state.quant_type != "nf4":
            raise RuntimeError("Expected NF4 quantization.")

        if not state.nested:
            raise RuntimeError("Double quantization is disabled.")

        if layer is quantized_layers[0]:
            print("\n=== Quantization Verification ===")
            print(f"Weight dtype: {layer.weight.dtype}")
            print(f"Compute dtype: {layer.compute_dtype}")
            print(f"Quantization type: {state.quant_type}")
            print(f"Double quantization: {state.nested}")

    print("GPU parameter placement: PASSED")
    print("Quantization verification: PASSED")


def main() -> None:
    """Run the model loading feasibility experiment."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA build: {torch.version.cuda}")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    print_memory_stats("Before Model Loading")

    start_time = time.perf_counter()

    model, tokenizer = load_model()

    torch.cuda.synchronize()

    loading_time = time.perf_counter() - start_time

    print_memory_stats("After Model Loading")

    print(f"\nLoading time: {loading_time:.2f} seconds")
    print(f"Tokenizer class: {type(tokenizer).__name__}")

    verify_model(model)

    print("\nModel loading feasibility check passed.")


if __name__ == "__main__":
    main()
