"""Verify local Qwen3 inference and measure GPU memory consumption."""

import argparse
import time

from load_model import (
    MAX_SEQUENCE_LENGTH,
    MIB,
    load_model,
    print_memory_stats,
)

from unsloth import FastLanguageModel

import torch


MAX_NEW_TOKENS = 128

QUESTION = (
    "Explain what a relational database is in two short sentences."
)

DATABASE_SCHEMA = """
CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    salary REAL NOT NULL,
    department_id INTEGER,
    FOREIGN KEY (department_id)
        REFERENCES departments(department_id)
);
""".strip()


SQL_QUESTION = (
    "List the names and salaries of employees who work in "
    "the Engineering department and earn more than 50000, "
    "ordered by salary from highest to lowest."
)


SQL_INSTRUCTION = """
You are an expert SQLite query generator.

Generate a single SQLite SELECT query that answers the question
using the provided database schema.

Requirements:
- Use only tables and columns present in the schema.
- Respect primary key and foreign key relationships.
- Return only the SQL query.
- Do not include explanations or Markdown code fences.
- Do not generate statements that modify the database.

Database schema:
{schema}

Question:
{question}
""".strip()


def build_sql_prompt(schema: str, question: str) -> str:
    """Build a schema-aware Text-to-SQL instruction."""

    return SQL_INSTRUCTION.format(
        schema=schema,
        question=question,
    )


def prepare_inputs(tokenizer, question: str):
    """Format a non-thinking chat prompt and tokenize it."""

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    print("\n=== Formatted Prompt ===")
    print(prompt)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda:0")

    input_length = inputs["input_ids"].shape[1]

    if input_length + MAX_NEW_TOKENS > MAX_SEQUENCE_LENGTH:
        raise ValueError("Requested generation exceeds sequence length.")

    return inputs


@torch.inference_mode()
def generate_response(model, tokenizer, inputs, max_new_tokens: int):
    """Generate a response using greedy decoding."""

    return model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )


def main() -> None:
    """Run warm-up and measured inference."""

    parser = argparse.ArgumentParser(
        description="Verify Qwen3 inference capabilities."
    )

    parser.add_argument(
        "--sql",
        action="store_true",
        help="Run schema-aware Text-to-SQL generation.",
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    model, tokenizer = load_model()

    FastLanguageModel.for_inference(model)
    model.eval()

    print_memory_stats("After Model Loading")

    if args.sql:
        print("\n=== Text-to-SQL Inference ===")

        question = build_sql_prompt(
            schema=DATABASE_SCHEMA,
            question=SQL_QUESTION,
        )
    else:
        print("\n=== General Inference ===")
        question = QUESTION

    inputs = prepare_inputs(tokenizer, question)

    input_length = inputs["input_ids"].shape[1]

    print("\n=== Input Information ===")
    print(f"Input tokens: {input_length}")
    print(f"Input device: {inputs['input_ids'].device}")
    print(f"Maximum new tokens: {MAX_NEW_TOKENS}")

    print("\n=== Warm-Up Inference ===")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    warmup_output = generate_response(
        model,
        tokenizer,
        inputs,
        max_new_tokens=8,
    )

    torch.cuda.synchronize()

    print_memory_stats("Warm-Up Memory")

    del warmup_output

    print("Warm-up completed.")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    initial_allocated = torch.cuda.memory_allocated()

    print_memory_stats("Before Measured Inference")

    start_time = time.perf_counter()

    outputs = generate_response(
        model,
        tokenizer,
        inputs,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    torch.cuda.synchronize()

    generation_time = time.perf_counter() - start_time

    peak_allocated = torch.cuda.max_memory_allocated()

    additional_memory = peak_allocated - initial_allocated

    print_memory_stats("After Measured Inference")

    generated_ids = outputs[0, input_length:]

    generated_tokens = generated_ids.numel()

    reached_eos = (
        generated_tokens > 0
        and generated_ids[-1].item() == tokenizer.eos_token_id
    )

    decoded_response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    if not isinstance(decoded_response, str):
        raise TypeError("Expected a single decoded response.")

    response = decoded_response.strip()

    tokens_per_second = generated_tokens / generation_time

    print("\n=== Generated Response ===")
    print(response)

    print("\n=== Inference Results ===")
    print(f"Input tokens: {input_length}")
    print(f"Generated tokens: {generated_tokens}")
    print(f"Reached EOS: {reached_eos}")
    print(f"Total tokens: {input_length + generated_tokens}")
    print(f"Generation latency: {generation_time:.3f} seconds")
    print(f"Throughput: {tokens_per_second:.2f} tokens/second")
    print(f"Additional peak allocation: {additional_memory / MIB:.2f} MiB")

    if not response:
        raise RuntimeError("The model generated an empty response.")

    if "<think>" in response or "</think>" in response:
        raise RuntimeError("Unexpected thinking tags in the response.")

    print("\nInference feasibility check passed.")


if __name__ == "__main__":
    main()
