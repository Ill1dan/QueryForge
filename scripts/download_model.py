"""Download and verify the quantized Qwen3 model checkpoint."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open


MODEL_ID = "unsloth/Qwen3-14B-bnb-4bit"
MODEL_REVISION = "b455922269e4678c84f854fe38a6993d73614a1e"
MODEL_ALLOW_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.jinja",
    "merges.txt",
]

GIB = 1024**3


def download_checkpoint() -> Path:
    """Download the pinned model checkpoint and tokenizer."""

    snapshot_path = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=MODEL_ALLOW_PATTERNS,
        max_workers=2,
    )

    return Path(snapshot_path)


def verify_checkpoint(model_path: Path) -> None:
    """Verify weight shards against the Safetensors index."""

    index_path = model_path / "model.safetensors.index.json"

    with index_path.open(encoding="utf-8") as file:
        index = json.load(file)

    weight_map = index["weight_map"]
    shard_names = sorted(set(weight_map.values()))

    print("\n=== Checkpoint Information ===")
    print(f"Number of shards: {len(shard_names)}")
    print(f"Indexed tensors: {len(weight_map)}")

    if len(shard_names) != 2:
        raise RuntimeError("Unexpected number of model shards.")

    total_size = 0

    for shard_name in shard_names:
        shard_path = model_path / shard_name

        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing shard: {shard_name}")

        file_size = shard_path.stat().st_size
        total_size += file_size

        expected_keys = {
            key
            for key, filename in weight_map.items()
            if filename == shard_name
        }

        with safe_open(shard_path, framework="pt", device="cpu") as file:
            actual_keys = set(file.keys())

        if actual_keys != expected_keys:
            raise RuntimeError(
                f"Tensor index mismatch in {shard_name}"
            )

        print(f"\nShard: {shard_name}")
        print(f"Size: {file_size / GIB:.3f} GiB")
        print(f"Tensor count: {len(actual_keys)}")
        print("Index verification: PASSED")

    print(f"\nTotal weight storage: {total_size / GIB:.3f} GiB")

    print("\n=== Sample Tensor Names ===")

    for name in sorted(weight_map)[:10]:
        print(name)

    print("\nCheckpoint structure verification passed.")


def main() -> None:
    """Download and inspect the selected Qwen3 checkpoint."""

    print(f"Model: {MODEL_ID}")
    print(f"Revision: {MODEL_REVISION}")

    model_path = download_checkpoint()

    print(f"\nSnapshot path: {model_path}")

    verify_checkpoint(model_path)


if __name__ == "__main__":
    main()