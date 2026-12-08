
from pathlib import Path


def save_checkpoint(model, tokenizer, run_id):

    checkpoint_path = Path("checkpoints") / run_id

    checkpoint_path.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save_pretrained(
        checkpoint_path,
        safe_serialization=True
    )

    tokenizer.save_pretrained(checkpoint_path)

    size_bytes = sum(
        file.stat().st_size
        for file in checkpoint_path.rglob("*")
        if file.is_file()
    )

    size_mb = size_bytes / 1_000_000

    print("\n===== CHECKPOINT SAVED =====")
    print(f"Path: {checkpoint_path}")
    print(f"Checkpoint size: {size_mb:.2f} MB")

    return {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_size_mb": size_mb
    }
