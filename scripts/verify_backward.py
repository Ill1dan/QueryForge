"""Verify supervised QLoRA forward and backward propagation."""

import os
import time

from load_model import (
    MAX_SEQUENCE_LENGTH,
    MIB,
    load_model,
    print_memory_stats,
)
from verify_inference import (
    DATABASE_SCHEMA,
    SQL_QUESTION,
    build_sql_prompt,
)
from verify_lora import (
    attach_lora,
    verify_trainable_parameters,
)

from unsloth import FastLanguageModel

import torch


REFERENCE_SQL = """
SELECT e.employee_name, e.salary
FROM employees AS e
JOIN departments AS d
    ON e.department_id = d.department_id
WHERE d.department_name = 'Engineering'
    AND e.salary > 50000
ORDER BY e.salary DESC;
""".strip()


def extend_prompt(
    tokenizer,
    prompt: str,
    target_tokens: int,
) -> list[int]:
    """Extend a synthetic prompt to an exact active token count."""

    if DATABASE_SCHEMA not in prompt:
        raise ValueError("Database schema missing from prompt.")

    original_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    if len(original_ids) > target_tokens:
        raise ValueError("Original prompt exceeds target length.")

    if len(original_ids) == target_tokens:
        return original_ids

    for repetitions in range(target_tokens + 1):
        comment = "/*" + (" x" * repetitions) + " */\n"

        extended_prompt = prompt.replace(
            DATABASE_SCHEMA,
            comment + DATABASE_SCHEMA,
            1,
        )

        extended_ids = tokenizer(
            extended_prompt,
            add_special_tokens=False,
        )["input_ids"]

        if len(extended_ids) == target_tokens:
            return extended_ids

    raise RuntimeError("Unable to construct exact prompt length.")


def prepare_training_example(
    tokenizer,
    target_length: int | None = None,
) -> dict[str, torch.Tensor]:
    """Build one response-only supervised training example."""

    instruction = build_sql_prompt(
        schema=DATABASE_SCHEMA,
        question=SQL_QUESTION,
    )

    messages = [
        {
            "role": "user",
            "content": instruction,
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    response_ids = tokenizer(
        REFERENCE_SQL,
        add_special_tokens=False,
    )["input_ids"]

    response_ids.append(tokenizer.eos_token_id)

    if target_length is not None:
        if target_length > MAX_SEQUENCE_LENGTH:
            raise ValueError("Requested length exceeds model budget.")

        prompt_budget = target_length - len(response_ids)

        if prompt_budget <= 0:
            raise ValueError("Insufficient space for the prompt.")

        prompt_ids = extend_prompt(
            tokenizer,
            prompt,
            prompt_budget,
        )

    token_ids = prompt_ids + response_ids

    if target_length is not None and len(token_ids) != target_length:
        raise RuntimeError("Incorrect training sequence length.")

    if len(token_ids) > MAX_SEQUENCE_LENGTH:
        raise ValueError("Training example exceeds sequence length.")

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device="cuda:0",
    )

    attention_mask = torch.ones_like(input_ids)

    labels = input_ids.clone()
    labels[:, :len(prompt_ids)] = -100

    supervised_tokens = (labels != -100).sum().item()

    print("\n=== Training Example ===")
    print(f"Prompt tokens: {len(prompt_ids)}")
    print(f"Response tokens including EOS: {len(response_ids)}")
    print(f"Total tokens: {len(token_ids)}")
    print(f"Active tokens: {attention_mask.sum().item()}")
    print(f"Supervised tokens: {supervised_tokens}")
    print(f"Input shape: {input_ids.shape}")
    print(f"Attention mask shape: {attention_mask.shape}")
    print(f"Labels shape: {labels.shape}")

    print("\n=== Supervised Target ===")
    print(tokenizer.decode(response_ids, skip_special_tokens=False))

    if supervised_tokens != len(response_ids):
        raise RuntimeError("Incorrect supervised token count.")

    if not torch.all(labels[:, :len(prompt_ids)] == -100):
        raise RuntimeError("Prompt masking failed.")

    if not torch.equal(
        labels[:, len(prompt_ids):],
        input_ids[:, len(prompt_ids):],
    ):
        raise RuntimeError("Response labels do not match target.")

    if labels[0, -1].item() != tokenizer.eos_token_id:
        raise RuntimeError("Missing supervised EOS token.")

    print("\nResponse-only masking: PASSED")
    print("EOS verification: PASSED")

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def verify_gradients(model: torch.nn.Module) -> None:
    """Verify finite adapter gradients and frozen base parameters."""

    trainable_tensors = 0
    missing_gradients = 0
    nonzero_gradients = 0
    frozen_gradients = 0
    gradient_bytes = 0

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            if parameter.grad is not None:
                frozen_gradients += 1
            continue

        trainable_tensors += 1

        if parameter.grad is None:
            missing_gradients += 1
            continue

        gradient = parameter.grad

        if not torch.isfinite(gradient).all().item():
            raise RuntimeError(f"Non-finite gradient: {name}")

        if torch.count_nonzero(gradient).item() > 0:
            nonzero_gradients += 1

        gradient_bytes += gradient.numel() * gradient.element_size()

    print("\n=== Gradient Verification ===")
    print(f"Trainable tensors: {trainable_tensors}")
    print(f"Missing gradients: {missing_gradients}")
    print(f"Nonzero gradient tensors: {nonzero_gradients}")
    print(f"Frozen parameters with gradients: {frozen_gradients}")
    print(f"Gradient storage: {gradient_bytes / MIB:.2f} MiB")

    if missing_gradients:
        raise RuntimeError("Some trainable tensors lack gradients.")

    if nonzero_gradients == 0:
        raise RuntimeError("All adapter gradients are zero.")

    if frozen_gradients:
        raise RuntimeError("Frozen parameters received gradients.")

    print("Gradient verification: PASSED")


def main() -> None:
    """Perform one supervised forward and backward pass."""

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

    batch = prepare_training_example(tokenizer)

    model.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    initial_memory = torch.cuda.memory_allocated()

    print_memory_stats("Before Forward Pass")

    print("\n=== Training Forward Pass ===")

    start_time = time.perf_counter()

    with torch.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
    ):
        outputs = model(
            **batch,
            use_cache=False,
        )

        loss = outputs.loss

    torch.cuda.synchronize()

    forward_time = time.perf_counter() - start_time

    if loss is None or not torch.isfinite(loss).item():
        raise RuntimeError("Invalid training loss.")

    if not loss.requires_grad:
        raise RuntimeError("Loss is disconnected from gradients.")

    print(f"Loss: {loss.item():.6f}")
    print(f"Loss dtype: {loss.dtype}")
    print(f"Requires gradients: {loss.requires_grad}")
    print(f"Forward duration: {forward_time:.3f} seconds")

    print_memory_stats("After Forward Pass")

    print("\n=== Backward Pass ===")

    start_time = time.perf_counter()

    loss.backward()

    torch.cuda.synchronize()

    backward_time = time.perf_counter() - start_time

    peak_memory = torch.cuda.max_memory_allocated()

    print(f"Backward duration: {backward_time:.3f} seconds")

    print_memory_stats("After Backward Pass")

    verify_gradients(model)

    print("\n=== Training Memory Summary ===")
    print(f"Initial allocation: {initial_memory / MIB:.2f} MiB")
    print(f"Peak allocation: {peak_memory / MIB:.2f} MiB")
    print(
        f"Additional peak allocation: "
        f"{(peak_memory - initial_memory) / MIB:.2f} MiB"
    )

    print("\nForward propagation: PASSED")
    print("Backward propagation: PASSED")
    print("No optimizer update performed.")


if __name__ == "__main__":
    main()
