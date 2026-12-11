#!/usr/bin/env python3
"""Convert SmolLM2 (Hugging Face) for run_bigendian_mipspro.c

Run this on a PC, not on IRIX. Needs Python 3 and numpy. MODEL_DIR has to contain
config.json, model.safetensors and tokenizer.json.

  python3 convert_smollm2.py MODEL_DIR smollm2-135m.bin
  python3 convert_smollm2.py MODEL_DIR --tokenizer tokenizer_smollm2.bin

All values in the files are little endian. The program swaps them on IRIX.

Model file, 256 byte header padded with zeros:
  uint32 magic "ak42", int32 version (3)
  int32  dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
  int32  shared_classifier  1 = the classifier is the token embedding table
  int32  dtype              0 = float32, 1 = bfloat16
  int32  tokenizer          0 = sentencepiece, 1 = byte level BPE
  int32  chat_template      0 = Llama 2 [INST], 1 = ChatML
  float  rope_theta, norm_eps
followed by the weights in the same order as in the original llama2.c files.

Tokenizer file: same as the original tokenizer.bin, then for each token the two int32 ids
it is merged from, or -1 -1.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

MAGIC = 0x616B3432
VERSION = 3
HEADER_SIZE = 256
NO_MERGE_SCORE = -1e11  # below the limit in encode(), such a token is never the result of a merge
DTYPES = {"F32": (0, "<u4"), "BF16": (1, "<u2")}  # kept as integers, the bits are only copied


class SafeTensors:
    def __init__(self, path):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.header.pop("__metadata__", None)
        self.data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
        self.used = set()

    def get(self, name, shape):
        info = self.header[name]
        if tuple(info["shape"]) != shape:
            sys.exit(f"{name}: shape is {info['shape']}, expected {shape}")
        self.used.add(name)
        first, last = info["data_offsets"]
        return self.data[first:last].view(DTYPES[info["dtype"]][1]).reshape(shape)


def check_config(c):
    heads = c["num_attention_heads"]
    head_size = c["hidden_size"] // heads
    problems = []
    if c["model_type"] != "llama":
        problems.append(f"model_type {c['model_type']}")
    if c.get("hidden_act", "silu") != "silu":
        problems.append(f"hidden_act {c['hidden_act']}")
    if c.get("attention_bias") or c.get("mlp_bias"):
        problems.append("biases")
    if c.get("rope_scaling"):
        problems.append("rope_scaling")
    if c["hidden_size"] % heads or (c.get("head_dim") or head_size) != head_size:
        problems.append("head_dim is not hidden_size / num_attention_heads")
    if problems:
        sys.exit("unsupported model: " + ", ".join(problems))


def rope_order(w, heads):
    """HF splits each head into halves (all real, all imaginary parts), we need pairs."""
    rows, cols = w.shape
    return w.reshape(heads, 2, rows // heads // 2, cols).swapaxes(1, 2).reshape(rows, cols)


def convert_model(model_dir, out_path, max_seq_len):
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    check_config(c)
    tensors = SafeTensors(os.path.join(model_dir, "model.safetensors"))
    dtypes = {t["dtype"] for t in tensors.header.values()}
    if len(dtypes) != 1 or not dtypes <= set(DTYPES):
        sys.exit(f"unsupported weight types {sorted(dtypes)}")

    dim = c["hidden_size"]
    hidden = c["intermediate_size"]
    layers = c["num_hidden_layers"]
    heads = c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads") or heads
    kv_dim = dim // heads * kv_heads
    vocab = c["vocab_size"]
    seq_len = min(max_seq_len, c["max_position_embeddings"])
    shared = int(bool(c.get("tie_word_embeddings")))

    header = struct.pack("<Ii", MAGIC, VERSION)
    header += struct.pack("<7i", dim, hidden, layers, heads, kv_heads, vocab, seq_len)
    header += struct.pack("<4i", shared, DTYPES[dtypes.pop()][0], 1, 1)
    header += struct.pack("<2f", c.get("rope_theta", 10000.0), c["rms_norm_eps"])

    def layer(l, name, *shape):
        return tensors.get(f"model.layers.{l}.{name}.weight", shape)

    with open(out_path, "wb") as f:
        f.write(header.ljust(HEADER_SIZE, b"\0"))
        tensors.get("model.embed_tokens.weight", (vocab, dim)).tofile(f)
        for l in range(layers):
            layer(l, "input_layernorm", dim).tofile(f)
        for l in range(layers):
            rope_order(layer(l, "self_attn.q_proj", dim, dim), heads).tofile(f)
        for l in range(layers):
            rope_order(layer(l, "self_attn.k_proj", kv_dim, dim), kv_heads).tofile(f)
        for l in range(layers):
            layer(l, "self_attn.v_proj", kv_dim, dim).tofile(f)
        for l in range(layers):
            layer(l, "self_attn.o_proj", dim, dim).tofile(f)
        for l in range(layers):
            layer(l, "post_attention_layernorm", dim).tofile(f)
        for l in range(layers):
            layer(l, "mlp.gate_proj", hidden, dim).tofile(f)
        for l in range(layers):
            layer(l, "mlp.down_proj", dim, hidden).tofile(f)
        for l in range(layers):
            layer(l, "mlp.up_proj", hidden, dim).tofile(f)
        tensors.get("model.norm.weight", (dim,)).tofile(f)
        if not shared:
            tensors.get("lm_head.weight", (vocab, dim)).tofile(f)

    unused = set(tensors.header) - tensors.used - {"lm_head.weight"}
    if unused:
        os.remove(out_path)
        sys.exit(f"unsupported model, unknown weights: {sorted(unused)[:5]}")
    print(f"{out_path}: {os.path.getsize(out_path) / 1e6:.0f} MB, context {seq_len} tokens")


def byte_decoder():
    """GPT-2 writes each byte as a printable character. Returns character -> byte."""
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    chars = {chr(b): b for b in printable}
    others = [b for b in range(256) if b not in printable]
    chars.update({chr(256 + i): b for i, b in enumerate(others)})
    return chars


def convert_tokenizer(model_dir, out_path):
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        t = json.load(f)
    # encode_bpe() implements exactly this kind of pre-tokenizer
    steps = [(s["type"], s.get("individual_digits"), s.get("add_prefix_space"))
             for s in (t["pre_tokenizer"] or {}).get("pretokenizers", [])]
    if t["model"]["type"] != "BPE" or t["normalizer"] or \
            steps != [("Digits", True, None), ("ByteLevel", None, False)]:
        sys.exit("unsupported tokenizer")

    vocab = t["model"]["vocab"]
    special = {a["id"]: a["content"] for a in t["added_tokens"]}
    if [special.get(i) for i in range(3)] != ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        sys.exit("unsupported special tokens")
    merged = {}
    for rank, merge in enumerate(t["model"]["merges"]):
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        token = vocab[left + right]
        if token in merged:
            sys.exit(f"token {token} is the result of more than one merge")
        merged[token] = (rank, vocab[left], vocab[right])

    chars = byte_decoder()
    strings = [None] * len(vocab)
    for text, i in vocab.items():
        strings[i] = text.encode() if i in special else bytes(chars[ch] for ch in text)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<i", max(map(len, strings))))
        for i, s in enumerate(strings):
            score = -float(merged[i][0]) if i in merged else NO_MERGE_SCORE
            f.write(struct.pack("<fi", score, len(s)) + s)
        for i in range(len(strings)):
            f.write(struct.pack("<2i", *(merged[i][1:] if i in merged else (-1, -1))))
    print(f"{out_path}: {len(strings)} tokens")


def main():
    p = argparse.ArgumentParser(description="Convert SmolLM2 for run_bigendian_mipspro.c")
    p.add_argument("model_dir", help="directory with the Hugging Face files")
    p.add_argument("output", nargs="?", help="model file to write")
    p.add_argument("--tokenizer", metavar="FILE", help="tokenizer file to write")
    p.add_argument("--seq-len", type=int, default=2048,
                   help="max. context length, needs memory for the KV cache (default 2048)")
    args = p.parse_args()
    if not args.output and not args.tokenizer:
        p.error("nothing to do, name a model file or use --tokenizer")
    if args.seq_len < 1:
        p.error("--seq-len must be positive")
    if args.output:
        convert_model(args.model_dir, args.output, args.seq_len)
    if args.tokenizer:
        convert_tokenizer(args.model_dir, args.tokenizer)


if __name__ == "__main__":
    main()
