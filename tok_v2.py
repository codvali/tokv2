# -*- coding: utf-8 -*-
"""Adaptor TokV2 — interfata compatibila cu BPETokenizer pentru trainer/probe.
Byte-level BPE (tokenizers HF): ZERO unk, orice caracter/emoji merge.
ID-uri: 0=pad 1=bos 2=eos (la fel ca v1 pentru compatibilitate cod).
encode_fast(text, add_bos) -> [bos]+tokens  (FARA eos la final — curat,
spre deosebire de v1 unde encode_fast adauga mereu eos).
"""
import os
from tokenizers import Tokenizer


class TokV2:
    def __init__(self, path=None):
        path = path or os.environ.get("TOKV2_JSON", "tokenizer_chat_v2_32k.json")
        self.t = Tokenizer.from_file(path)
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.vocab_size = self.t.get_vocab_size()

    def encode_fast(self, text, add_bos=False):
        ids = self.t.encode(text).ids
        return ([self.bos_id] + ids) if add_bos else ids

    def decode(self, ids):
        return self.t.decode(list(ids), skip_special_tokens=True)
