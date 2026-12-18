# TokV2

> A tiny byte-level BPE adapter for LLM trainers — zero `unk`, every
> character survives, Romanian diacritics included.

**Author / Owner:** Condei Valentin · **License:** MIT (free forever)
**Contact:** valentincondei@yahoo.com

---

## What it is

A 25-line adapter over HuggingFace `tokenizers` that gives your
trainer a clean, predictable contract:

```python
from tok_v2 import TokV2
tok = TokV2("tokenizer.json")
ids = tok.encode_fast("ce faci?", add_bos=True)  # [1, ...tokens]
text = tok.decode(ids)
```

## Design decisions (why it's shaped this way)

- **byte-level BPE** → *zero* `unk` tokens — any character, emoji
  or diacritic (`ăîșțâ`) encodes losslessly.
- **id layout**: `0=pad 1=bos 2=eos` — same as our v1, so trainer
  code didn't change.
- **`encode_fast` never appends `eos`** — v1 silently appended it
  and corrupted our EOS-supervised loss. The fix: explicit control.
- **`decode` skips special tokens** by default.

## Note on the vocab

This repo shares the adapter + the design rationale. The trained
vocabulary itself (`tokenizer_*.json`, built on a proprietary
Romanian corpus) is **not** included — it's what makes our model
Romanian-first. Train your own with `tokenizers` BPE trainer, or
contact us.

## Requirements

```bash
pip install tokenizers
```

---

Made with ❤ in Romania — MIT, free forever.
