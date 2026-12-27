#!/usr/bin/env python3
"""End-to-end Circassian speech-to-text pipeline: CircassianASR-1.0 -> CircassianGEC-0.6B-1.0."""

from __future__ import annotations

import argparse

from circassian_asr import CircassianASR
from circassian_gec import CircassianGEC


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio and apply GEC post-processing")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--asr-repo", default="itbze/CircassianASR-1.0")
    parser.add_argument("--gec-repo", default="itbze/CircassianGEC-0.6B-1.0")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    asr = CircassianASR.from_pretrained(args.asr_repo, device=args.device)
    gec = CircassianGEC.from_pretrained(args.gec_repo, device=args.device)

    raw_text = asr.transcribe(args.audio)
    final_text = gec.correct(raw_text, mode="asr")

    print("RAW ASR:", raw_text)
    print("POST-PROCESSED:", final_text)


if __name__ == "__main__":
    main()
