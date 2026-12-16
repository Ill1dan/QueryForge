"""Inspect Qwen3 architecture, quantization and tokenizer configuration."""

from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

from download_model import MODEL_ID, MODEL_REVISION


def download_model_metadata() -> Path:
    """Download configuration and tokenizer files without model weights."""

    model_path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
        ],
    )

    return Path(model_path)


def inspect_model_config(model_path: Path) -> None:
    """Display the model architecture and quantization settings."""

    config = AutoConfig.from_pretrained(
        model_path,
        local_files_only=True,
    )

    print("\n=== Model Architecture ===")
    print(f"Model type: {config.model_type}")
    print(f"Architecture: {config.architectures}")
    print(f"Hidden size: {config.hidden_size}")
    print(f"Intermediate size: {config.intermediate_size}")
    print(f"Transformer layers: {config.num_hidden_layers}")
    print(f"Attention heads: {config.num_attention_heads}")
    print(f"Key-value heads: {config.num_key_value_heads}")
    print(f"Head dimension: {config.head_dim}")
    print(f"Vocabulary size: {config.vocab_size}")
    print(f"Maximum positions: {config.max_position_embeddings}")
    print(f"Activation function: {config.hidden_act}")
    print(f"Tied embeddings: {config.tie_word_embeddings}")

    print("\n=== Quantization Configuration ===")

    quant_config = config.quantization_config

    if hasattr(quant_config, "to_dict"):
        quant_config = quant_config.to_dict()

    for key, value in quant_config.items():
        print(f"{key}: {value}")


def inspect_tokenizer(model_path: Path) -> None:
    """Inspect special tokens and a sample Text-to-SQL prompt."""

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    print("\n=== Tokenizer Information ===")
    print(f"Tokenizer class: {type(tokenizer).__name__}")
    print(f"Base vocabulary size: {tokenizer.vocab_size}")
    print(f"Total tokenizer length: {len(tokenizer)}")
    print(f"Fast tokenizer: {tokenizer.is_fast}")
    print(f"Padding side: {tokenizer.padding_side}")

    print("\n=== Special Tokens ===")
    print(f"BOS token: {tokenizer.bos_token!r}")
    print(f"BOS token ID: {tokenizer.bos_token_id}")
    print(f"EOS token: {tokenizer.eos_token!r}")
    print(f"EOS token ID: {tokenizer.eos_token_id}")
    print(f"PAD token: {tokenizer.pad_token!r}")
    print(f"PAD token ID: {tokenizer.pad_token_id}")

    print("\n=== Chat Template ===")
    print(f"Chat template available: {bool(tokenizer.chat_template)}")

    if not tokenizer.chat_template:
        raise RuntimeError("The tokenizer has no chat template.")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a Text-to-SQL assistant. "
                "Generate a valid SQLite query using the provided schema. "
                "Return only the SQL query."
            ),
        },
        {
            "role": "user",
            "content": (
                "Database schema:\n"
                "students(id, name, department_id, cgpa)\n"
                "departments(id, department_name)\n\n"
                "Question:\n"
                "Find the names of students who have a CGPA greater than 3.5."
            ),
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    print("\n=== Formatted Prompt ===")
    print(prompt)

    token_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    print("\n=== Tokenization Results ===")
    print(f"Character count: {len(prompt)}")
    print(f"Token count: {len(token_ids)}")
    print(f"First 20 token IDs: {token_ids[:20]}")

    print("\n=== First 20 Tokens ===")

    tokens = tokenizer.convert_ids_to_tokens(token_ids[:20])

    for token_id, token in zip(token_ids[:20], tokens):
        print(f"{token_id:>8}  {token!r}")

    decoded_prompt = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    print("\n=== Round-Trip Verification ===")
    print(f"Original prompt recovered: {decoded_prompt == prompt}")


def main() -> None:
    """Run model configuration and tokenizer inspection."""

    print(f"Model: {MODEL_ID}")

    model_path = download_model_metadata()

    print(f"Snapshot path: {model_path}")
    print(f"Model revision: {model_path.name}")

    if model_path.name != MODEL_REVISION:
        raise RuntimeError("Resolved model revision does not match.")

    print("Pinned revision verification: PASSED")

    inspect_model_config(model_path)
    inspect_tokenizer(model_path)

    print("\nModel metadata inspection completed.")


if __name__ == "__main__":
    main()