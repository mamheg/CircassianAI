#!/usr/bin/env python3
"""Standalone inference wrapper for itbze/CircassianASR-1.0 (kbd + ady + ru)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gigaam
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

DEFAULT_REPO_ID = "itbze/CircassianASR-1.0"
PALOCHKA = "\u04c0"  # Ӏ


def _to_cyrillic_palochka(text: str) -> str:
    text = re.sub(r"(?<=[А-Яа-яЁё\u04c0])I", PALOCHKA, text)
    text = re.sub(r"I(?=[А-Яа-яЁё\u04c0])", PALOCHKA, text)
    return text


class CircassianASR:
    """Unified East Circassian (Kabardian, kbd), West Circassian (Adyghe, ady), and Russian (ru) Conformer-CTC ASR."""

    def __init__(
        self,
        ckpt_path: str | Path,
        translit_map_path: str | Path,
        device: str | None = None,
        canonical_palochka: bool = True,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.canonical_palochka = canonical_palochka
        self.rev_map = {
            item["glyph"]: item["seq"]
            for item in json.loads(Path(translit_map_path).read_text(encoding="utf-8"))
        }
        self.model = gigaam.load_model(str(ckpt_path), device=self.device, fp16_encoder=False)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        device: str | None = None,
        **kwargs,
    ) -> "CircassianASR":
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(repo_id, "multi_stage2_infer.ckpt")
        tmap = hf_hub_download(repo_id, "translit_map.json")
        return cls(ckpt, tmap, device=device, **kwargs)

    def _decode_chunk(self, wave_16k: np.ndarray) -> str:
        wav_t = torch.from_numpy(wave_16k).unsqueeze(0).to(self.device)
        len_t = torch.tensor([len(wave_16k)], dtype=torch.long, device=self.device)
        use_cuda = self.device.startswith("cuda")
        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda" if use_cuda else "cpu",
            dtype=torch.bfloat16,
            enabled=use_cuda,
        ):
            feats, fl = self.model.preprocessor(wav_t, len_t)
            enc, el = self.model.encoder(feats, fl)
            dec = self.model.decoding.decode(self.model.head, enc, el)
        raw = dec[0][0] if isinstance(dec[0], (tuple, list)) else str(dec[0])
        text = "".join(self.rev_map.get(ch, ch) for ch in raw).strip()
        return _to_cyrillic_palochka(text) if self.canonical_palochka else text

    def transcribe_array(self, wave: np.ndarray, sr: int = 16000, chunk_sec: float = 20.0) -> str:
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != 16000:
            wave = resample_poly(wave, 16000, sr).astype(np.float32)
        if len(wave) == 0:
            return ""
        chunk_len = int(chunk_sec * 16000)
        parts = []
        for start in range(0, len(wave), chunk_len):
            seg = wave[start : start + chunk_len]
            if len(seg) >= 800:  # >= 50 ms
                txt = self._decode_chunk(seg)
                if txt:
                    parts.append(txt)
        return " ".join(parts).strip()

    def transcribe(self, audio_path: str | Path, chunk_sec: float = 20.0) -> str:
        wave, sr = sf.read(str(audio_path), dtype="float32")
        return self.transcribe_array(wave, sr=sr, chunk_sec=chunk_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio with CircassianASR-1.0")
    parser.add_argument("audio", help="Path to audio file (wav/flac/ogg)")
    parser.add_argument("--repo", default=DEFAULT_REPO_ID, help="Hugging Face repo ID")
    parser.add_argument("--device", default=None, help="Device (cuda / cpu)")
    args = parser.parse_args()

    asr = CircassianASR.from_pretrained(args.repo, device=args.device)
    print(asr.transcribe(args.audio))


if __name__ == "__main__":
    main()
