"""ChatML / tokenizer-aware formatting and dataset version manifest helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.utils.tracking import sha256_file

DEFAULT_SYSTEM_PROMPT = (
    "You are a specialized Vedic Astronomy (Jyotiṣa Gaṇita / Indian Mathematical Astronomy) assistant. "
    "Distinguish clearly between traditional Siddhāntic astronomy (Vedāṅga Jyotiṣa, Sūrya Siddhānta, "
    "Āryabhaṭīya, Brāhmasphuṭasiddhānta, Siddhānta Śiromaṇi), modern observational astronomy, and "
    "predictive astrology (Phalita Jyotiṣa). Cite classical texts when known, state uncertainty when "
    "sources disagree, and rely on deterministic astronomy tools for exact numerical calculations."
)


def to_chat_record(
    user_prompt: str,
    assistant_response: str,
    *,
    record_id: str,
    dataset_type: str,
    source: str,
    license_tag: str = "MIT",
    language: str = "en",
    verified_by: str = "human_or_engine",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    extra_messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build a schema-consistent conversational record with full provenance."""
    messages = [{"role": "system", "content": system_prompt}]
    if extra_messages:
        messages.extend(extra_messages)
    else:
        messages.append({"role": "user", "content": user_prompt.strip()})
        messages.append({"role": "assistant", "content": assistant_response.strip()})

    return {
        "id": record_id,
        "dataset_type": dataset_type,
        "source": source,
        "license": license_tag,
        "language": language,
        "verified_by": verified_by,
        "messages": messages,
    }


def render_with_tokenizer(messages: list[dict[str, str]], tokenizer: Any | None = None) -> str:
    """Render messages using the model's actual tokenizer chat template if loaded.

    Falls back to LFM2.5 ChatML-style delimiters ONLY when tokenizer is unavailable
    (e.g., offline validation). Always pass the loaded HF tokenizer during training.
    """
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
        except Exception:
            pass
    parts = ["<|startoftext|>"]
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    return "".join(parts)


def write_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_dataset_manifest(files: list[Path], out_path: str | Path, version: str = "0.1.0") -> Path:
    manifest = {
        "version": version,
        "files": [
            {
                "path": str(f),
                "rows": sum(1 for _ in f.open("r", encoding="utf-8") if _.strip()),
                "sha256": sha256_file(f),
            }
            for f in files
            if f.exists()
        ],
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    return dest
