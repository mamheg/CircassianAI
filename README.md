<p align="center">
  <img src="assets/CircassianAI.png" alt="CircassianAI logo" width="420">
</p>
<hr>

<h1 align="center">CircassianAI (itbze)</h1>

Inference wrappers, CLI tools, and end-to-end pipelines for **East Circassian (Kabardian, `kbd`)**, **West Circassian (Adyghe, `ady`)**, and **Russian (`ru`)** speech recognition and grammatical error correction models released by **itbze**.

## Models & Datasets on Hugging Face

| Resource | Type | Description | Link |
| :--- | :---: | :--- | :--- |
| **`CircassianASR-1.0`** | Model (`585M`) | Unified Conformer-CTC ASR for `kbd`, `ady`, and `ru` (with code-switching) | [`itbze/CircassianASR-1.0`](https://huggingface.co/itbze/CircassianASR-1.0) |
| **`CircassianGEC-0.6B-1.0`** | Model (`596M`) | Compact standalone GEC & ASR post-processor (`kbd`, `ady`, `ru`) | [`itbze/CircassianGEC-0.6B-1.0`](https://huggingface.co/itbze/CircassianGEC-0.6B-1.0) |
| **`Circassian-Speech-Synthetic`** | Dataset (`469.4 h`) | `303,421` verified multi-speaker synthetic clips (`kbd` + `ady`) | [`itbze/Circassian-Speech-Synthetic`](https://huggingface.co/datasets/itbze/Circassian-Speech-Synthetic) |
| **`Circassian-GEC-Synthetic`** | Dataset (`372k` pairs) | Paired GEC & ASR post-processing corpus (`kbd` + `ady` + `ru`) | [`itbze/Circassian-GEC-Synthetic`](https://huggingface.co/datasets/itbze/Circassian-GEC-Synthetic) |

## Installation

```bash
git clone https://github.com/mamheg/CircassianAI.git
cd CircassianAI
pip install -r requirements.txt
```

## Quick Start

### 1. Speech Recognition (`CircassianASR-1.0`)

```python
from circassian_asr import CircassianASR

asr = CircassianASR.from_pretrained("itbze/CircassianASR-1.0")
print(asr.transcribe("sample.wav"))
```

CLI:
```bash
python circassian_asr.py sample.wav
```

### 2. Grammatical Error Correction & ASR Post-Processing (`CircassianGEC-0.6B-1.0`)

```python
from circassian_gec import CircassianGEC

gec = CircassianGEC.from_pretrained("itbze/CircassianGEC-0.6B-1.0")

# Universal GEC (multi-line safe, auto-normalizes 1/I/|/ӏ -> Ӏ)
print(gec.correct("дауж ущыт си кьуэш?", mode="gec"))
# -> Дауэ ущыт, си къуэш?

# ASR post-processing (punctuation, casing, error correction)
print(gec.correct("салам алейкум дауэ ущыт сыт хъыбар щыӀэ", mode="asr"))
# -> Салам алейкум, дауэ ущыт, сыт хъыбар щыӀэ?
```

CLI:
```bash
python circassian_gec.py "Сэ нобэ школм сык1уащ ауэ си ныбжьэгъур къэк1уакъым"
```

### 3. End-to-End ASR → GEC Pipeline

```bash
python pipeline.py sample.wav
```

## License

Released under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Attribution to **Alim Mamheg / itbze** is required; for commercial licensing, please contact the author.

## Citation Information

```bibtex
@misc{itbze_circassian_ai_2026,
  author       = {Alim Mamheg},
  title        = {CircassianAI: ASR and GEC Models for East and West Circassian},
  year         = {2026},
  publisher    = {itbze},
  url          = {https://github.com/mamheg/CircassianAI}
}
```
