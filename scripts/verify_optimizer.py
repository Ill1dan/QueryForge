"""Verify repeated QLoRA optimizer updates and GPU memory stability."""

import argparse
import os
import time
from collections import Counter

from load_model import MIB, load_model, print_memory_stats
from verify_backward import prepare_training_example
from verify_inference import (
    build_sql_prompt,
    generate_response,
    prepare_inputs,
)
from verify_lora import attach_lora, verify_trainable_parameters

from unsloth import FastLanguageModel

import bitsandbytes as bnb
import torch
from peft import PeftModel


LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
NUM_UPDATES = 3

EVALUATION_SCHEMA = """
CREATE TABLE authors (
    author_id INTEGER PRIMARY KEY,
    author_name TEXT NOT NULL
);

CREATE TABLE books (
    book_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    publication_year INTEGER NOT NULL,
    author_id INTEGER,
    FOREIGN KEY (author_id)
        REFERENCES authors(author_id)
);
""".strip()


EVALUATION_QUESTION = (
    "List the titles and author names of books published "
    "after 2015, ordered by publication year from newest "
    "to oldest."
)


EVALUATION_MAX_NEW_TOKENS = 128


def create_optimizer(model: torch.nn.Module):
    """Create an 8-bit AdamW optimizer for trainable adapters."""

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    return bnb.optim.AdamW8bit(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def inspect_optimizer_state(optimizer) -> None:
    """Measure unique optimizer tensor storage by data type."""

    storage_by_dtype = Counter()
    seen_storage = set()

    for state in optimizer.state.values():
        for value in state.values():
            if not isinstance(value, torch.Tensor):
                continue

            storage = value.untyped_storage()

            storage_key = (
                str(value.device),
                storage.data_ptr(),
            )

            if storage_key in seen_storage:
                continue

            seen_storage.add(storage_key)

            storage_by_dtype[str(value.dtype)] += storage.nbytes()

    print("\n=== Optimizer State ===")
    print(f"Parameters with state: {len(optimizer.state)}")

    for dtype, size in sorted(storage_by_dtype.items()):
        print(f"{dtype}: {size / MIB:.4f} MiB")

    total_bytes = sum(storage_by_dtype.values())

    print(f"Total tensor storage: {total_bytes / MIB:.4f} MiB")

    if not optimizer.state:
        raise RuntimeError("Optimizer states were not initialized.")

    if storage_by_dtype["torch.uint8"] == 0:
        raise RuntimeError("No 8-bit optimizer states detected.")


def inspect_gradients(model: torch.nn.Module) -> None:
    """Verify finite gradients and compare LoRA A and B matrices."""

    nonzero_a = 0
    nonzero_b = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            if parameter.grad is not None:
                raise RuntimeError(
                    f"Frozen parameter received a gradient: {name}"
                )
            continue

        gradient = parameter.grad

        if gradient is None:
            raise RuntimeError(f"Missing gradient: {name}")

        if not torch.isfinite(gradient).all().item():
            raise RuntimeError(f"Non-finite gradient: {name}")

        if torch.count_nonzero(gradient).item() > 0:
            if ".lora_A." in name:
                nonzero_a += 1
            elif ".lora_B." in name:
                nonzero_b += 1

    print(f"Nonzero LoRA A gradients: {nonzero_a}")
    print(f"Nonzero LoRA B gradients: {nonzero_b}")

    if nonzero_a + nonzero_b == 0:
        raise RuntimeError("All adapter gradients are zero.")


def get_sample_adapter(model: torch.nn.Module):
    """Select a trainable LoRA B matrix for update verification."""

    for name, parameter in model.named_parameters():
        if ".lora_B." in name and parameter.requires_grad:
            return name, parameter

    raise RuntimeError("No trainable LoRA B matrix found.")


def accumulate_gradients(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    accumulation_steps: int,
) -> float:
    """Accumulate averaged gradients across multiple microbatches."""

    total_loss = 0.0

    for micro_step in range(1, accumulation_steps + 1):
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            outputs = model(
                **batch,
                use_cache=False,
            )

            loss = outputs.loss
            scaled_loss = loss / accumulation_steps

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at microbatch {micro_step}."
            )

        loss_value = loss.item()
        total_loss += loss_value

        scaled_loss.backward()

        del outputs, loss, scaled_loss

        if (
            micro_step == 1
            or micro_step % 4 == 0
            or micro_step == accumulation_steps
        ):
            allocated = torch.cuda.memory_allocated() / MIB
            peak = torch.cuda.max_memory_allocated() / MIB

            print(
                f"Microbatch {micro_step:02d}/{accumulation_steps:02d} | "
                f"Loss: {loss_value:.6f} | "
                f"Allocated: {allocated:.2f} MiB | "
                f"Peak: {peak:.2f} MiB"
            )

    return total_loss / accumulation_steps


@torch.inference_mode()
def evaluate_after_training(
    model: PeftModel,
    tokenizer,
) -> None:
    """Verify SQL generation after QLoRA optimizer updates."""

    print("\n" + "=" * 60)
    print("POST-TRAINING EVALUATION")
    print("=" * 60)

    print_memory_stats("Before Evaluation Mode")

    FastLanguageModel.for_inference(model)

    model.eval()
    model.config.use_cache = True

    if model.training:
        raise RuntimeError("Model is still in training mode.")

    active_adapters = model.active_adapters

    print("\n=== Evaluation Configuration ===")
    print(f"Training mode: {model.training}")
    print(f"Gradient tracking: {torch.is_grad_enabled()}")
    print(f"KV cache enabled: {model.config.use_cache}")
    print(f"Active adapters: {active_adapters}")

    if not active_adapters:
        raise RuntimeError("No active LoRA adapters found.")

    instruction = build_sql_prompt(
        schema=EVALUATION_SCHEMA,
        question=EVALUATION_QUESTION,
    )

    inputs = prepare_inputs(tokenizer, instruction)

    input_length = inputs["input_ids"].shape[1]

    print("\n=== Evaluation Input ===")
    print(f"Question: {EVALUATION_QUESTION}")
    print(f"Input tokens: {input_length}")

    print("\n=== Evaluation Warm-Up ===")

    warmup_output = generate_response(
        model,
        tokenizer,
        inputs,
        max_new_tokens=8,
    )

    torch.cuda.synchronize()

    del warmup_output

    print("Evaluation warm-up completed.")

    print_memory_stats("After Evaluation Warm-Up")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    outputs = generate_response(
        model,
        tokenizer,
        inputs,
        max_new_tokens=EVALUATION_MAX_NEW_TOKENS,
    )

    torch.cuda.synchronize()

    generation_time = time.perf_counter() - start_time

    generated_ids = outputs[0, input_length:]

    generated_tokens = generated_ids.numel()

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    reached_eos = (
        generated_tokens > 0
        and generated_ids[-1].item() == tokenizer.eos_token_id
    )

    if not response:
        raise RuntimeError("Empty evaluation response.")

    if "<think>" in response or "</think>" in response:
        raise RuntimeError("Unexpected reasoning tags.")

    tokens_per_second = generated_tokens / generation_time

    print("\n=== Generated SQL ===")
    print(response)

    print("\n=== Evaluation Results ===")
    print(f"Input tokens: {input_length}")
    print(f"Generated tokens: {generated_tokens}")
    print(f"Total tokens: {input_length + generated_tokens}")
    print(f"Reached EOS: {reached_eos}")
    print(f"Generation latency: {generation_time:.3f} seconds")
    print(f"Throughput: {tokens_per_second:.2f} tokens/second")

    print_memory_stats("After Evaluation Generation")

    print("\nPost-training generation completed.")
    print("SQL correctness requires separate verification.")


def main() -> None:
    """Perform three supervised optimizer updates."""

    parser = argparse.ArgumentParser(
        description="Verify QLoRA optimizer memory stability."
    )

    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Exact active sequence length for stress testing.",
    )

    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=1,
        help="Number of microbatches per optimizer update.",
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run SQL generation after optimizer updates.",
    )

    args = parser.parse_args()

    if args.gradient_accumulation < 1:
        parser.error("Gradient accumulation must be at least 1.")

    accumulation_steps = args.gradient_accumulation

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if os.getenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT") != "0":
        raise RuntimeError("Automatic INT8 conversion must be disabled.")

    base_model, tokenizer = load_model()

    model = attach_lora(base_model)

    FastLanguageModel.for_training(model)

    model.train()
    model.config.use_cache = False

    verify_trainable_parameters(model)

    if not model.is_gradient_checkpointing:
        raise RuntimeError("Gradient checkpointing is disabled.")

    batch = prepare_training_example(
        tokenizer,
        target_length=args.sequence_length,
    )

    optimizer = create_optimizer(model)

    sample_name, sample_parameter = get_sample_adapter(model)

    print("\n=== Optimizer Configuration ===")
    print(f"Optimizer: {type(optimizer).__name__}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Optimizer updates: {NUM_UPDATES}")
    print(f"Gradient accumulation: {accumulation_steps}")
    print(f"Microbatch size: {batch['input_ids'].shape[0]}")

    effective_batch_size = (
        batch["input_ids"].shape[0] * accumulation_steps
    )

    print(f"Effective batch size: {effective_batch_size}")

    print(
        f"Total forward/backward passes: "
        f"{NUM_UPDATES * accumulation_steps}"
    )
    print(f"Initial optimizer states: {len(optimizer.state)}")
    print(f"Sample adapter: {sample_name}")

    print_memory_stats("Before Training Updates")

    results = []

    for step in range(1, NUM_UPDATES + 1):
        print(f"\n{'=' * 50}")
        print(f"TRAINING UPDATE {step}/{NUM_UPDATES}")
        print(f"{'=' * 50}")

        optimizer.zero_grad(set_to_none=True)

        previous_weight = sample_parameter.detach().clone()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start_time = time.perf_counter()

        loss_value = accumulate_gradients(
            model=model,
            batch=batch,
            accumulation_steps=accumulation_steps,
        )

        inspect_gradients(model)

        optimizer.step()

        torch.cuda.synchronize()

        duration = time.perf_counter() - start_time

        weight_change = (
            sample_parameter.detach() - previous_weight
        ).abs().max().item()

        if not 0 < weight_change < float("inf"):
            raise RuntimeError("Invalid adapter weight update.")

        print(f"Loss: {loss_value:.6f}")
        print(f"Maximum sample weight change: {weight_change:.10f}")
        print(f"Update duration: {duration:.3f} seconds")
        print(
            f"Average time per microbatch: "
            f"{duration / accumulation_steps:.3f} seconds"
        )

        print_memory_stats(f"After Optimizer Update {step}")

        if step == 1:
            inspect_optimizer_state(optimizer)

        peak_allocated = torch.cuda.max_memory_allocated() / MIB
        peak_reserved = torch.cuda.max_memory_reserved() / MIB

        del previous_weight

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()

        retained_memory = torch.cuda.memory_allocated() / MIB
        free_memory = torch.cuda.mem_get_info()[0] / MIB

        results.append(
            {
                "step": step,
                "loss": loss_value,
                "duration": duration,
                "peak_allocated": peak_allocated,
                "peak_reserved": peak_reserved,
                "retained_memory": retained_memory,
                "free_memory": free_memory,
            }
        )

        print(f"Retained allocation: {retained_memory:.2f} MiB")
        print(f"Device free after cleanup: {free_memory:.2f} MiB")

    print("\n=== Training Update Summary ===")

    for result in results:
        print(
            f"Step {result['step']} | "
            f"Loss: {result['loss']:.6f} | "
            f"Time: {result['duration']:.3f}s | "
            f"Peak: {result['peak_allocated']:.2f} MiB | "
            f"Reserved: {result['peak_reserved']:.2f} MiB | "
            f"Retained: {result['retained_memory']:.2f} MiB | "
            f"Free: {result['free_memory']:.2f} MiB"
        )

    print_memory_stats("Final Training Memory")

    print("\nAll optimizer updates completed.")
    print("Sample adapter weight updates verified.")

    if args.evaluate:
        evaluate_after_training(
            model=model,
            tokenizer=tokenizer,
        )

    print("\nNo adapter checkpoint saved.")


if __name__ == "__main__":
    main()
