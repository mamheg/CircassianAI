#!/usr/bin/env python3
"""Standalone wrapper for itbze/CircassianGEC-0.6B-1.0 (kbd + ady + ru, universal GEC + [ASR] post-processor)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_REPO_ID = "itbze/CircassianGEC-0.6B-1.0"
PALOCHKA = "\u04c0"  # Ӏ


def normalize_circassian_palochka(text: str) -> str:
    """Normalize common chat/ASR palochka variants (ӏ, I, 1, |) inside Cyrillic words to Cyrillic Ӏ (U+04C0)."""
    text = text.replace("\u04cf", PALOCHKA)
    # Replace |, I, 1 when adjacent to Cyrillic letters (avoids breaking numbers like 100% or list items like "1) ")
    text = re.sub(r"(?<=[А-Яа-яЁё\u04c0])[I1|]", PALOCHKA, text)
    text = re.sub(r"[I1|](?=[А-Яа-яЁё\u04c0])", PALOCHKA, text)
    return text


class CircassianGEC:
    """Compact standalone GEC & ASR post-processor for East Circassian (kbd), West Circassian (ady), and Russian (ru)."""

    def __init__(self, model_path: str | Path = DEFAULT_REPO_ID, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            device_map={"": self.device},
            trust_remote_code=True,
        ).eval()

    @classmethod
    def from_pretrained(cls, repo_id: str = DEFAULT_REPO_ID, device: str | None = None) -> "CircassianGEC":
        return cls(repo_id, device=device)

    def _correct_line(self, line: str, mode: str) -> str:
        prefix = "[ASR]\n" if mode == "asr" else "Исправь текст:\n"
        content = prefix + line
        try:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
        enc = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False).to(self.device)
        enc.pop("token_type_ids", None)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=min(512, max(64, int(in_len * 1.5))),
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(out_ids[0, in_len:], skip_special_tokens=True).strip()

    def correct(
        self,
        text: str,
        mode: str = "gec",
        pre_normalize_palochka: bool = True,
    ) -> str:
        """Correct single-line or multi-line text while preserving line breaks."""
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        out_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                out_lines.append("")
                continue
            work = normalize_circassian_palochka(stripped) if pre_normalize_palochka else stripped
            out_lines.append(self._correct_line(work, mode=mode))
        return "\n".join(out_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Correct Circassian/Russian text with CircassianGEC-0.6B-1.0")
    parser.add_argument("text", nargs="*", help="Input text to correct")
    parser.add_argument("--mode", choices=["gec", "asr"], default="gec", help="Correction mode")
    parser.add_argument("--repo", default=DEFAULT_REPO_ID, help="Hugging Face repo ID")
    parser.add_argument("--device", default=None, help="Device (cuda / cpu)")
    args = parser.parse_args()

    sample = " ".join(args.text) if args.text else "дауж ущыт си кьуэш?"
    gec = CircassianGEC.from_pretrained(args.repo, device=args.device)
    print(gec.correct(sample, mode=args.mode))


if __name__ == "__main__":
    main()
