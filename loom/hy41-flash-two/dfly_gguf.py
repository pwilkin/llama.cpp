#!/usr/bin/env python3
"""The DFly2.1 drafter of Hy4.1-flash (tencent/Hy4.1-flash-INT4, model-00132-of-00132.safetensors) as one GGUF: matrices Q8_0, vectors F32.

usage: dfly_gguf.py SHARD.safetensors OUT.gguf   (needs numpy; the same input always gives the same bytes)
"""
import json
import struct
import sys

import numpy as np

HEADS, NOPE, VALUE, LATENT = 32, 192, 256, 512
META = {
    "general.architecture": "hy_v4_dfly", "general.name": "Hy4.1-flash DFly2.1",
    "hy_v4_dfly.block_count": 5, "hy_v4_dfly.block_size": 8, "hy_v4_dfly.embedding_length": 3072, "hy_v4_dfly.feed_forward_length": 9216,
    "hy_v4_dfly.vocab_size": 120832, "hy_v4_dfly.mask_token_id": 120009, "hy_v4_dfly.target_layers": [25, 29, 33, 37, 41],
    "hy_v4_dfly.correction_rank": 128, "hy_v4_dfly.correction_slots": 7,
}
LAYER = {
    "input_layernorm.weight": "attn_norm", "self_attn.q_a_proj.weight": "attn_q_a", "self_attn.q_a_layernorm.weight": "attn_q_a_norm",
    "self_attn.q_b_proj.weight": "attn_q_b", "self_attn.kv_a_proj_with_mqa.weight": "attn_kv_a_mqa", "self_attn.kv_a_layernorm.weight": "attn_kv_a_norm",
    "self_attn.learnable_sink_param": "attn_sinks", "self_attn.linear_gate.weight": "attn_gate", "self_attn.o_proj.weight": "attn_output",
    "self_attn.post_proj_norm.weight": "post_attention_norm", "post_attention_layernorm.weight": "ffn_norm",
    "mlp.gate_proj.weight": "ffn_gate", "mlp.up_proj.weight": "ffn_up", "mlp.down_proj.weight": "ffn_down",
}
GLOBAL = {
    "final_norm.weight": "output_norm.weight",
    "mtp_fusion.enorm.weight": "fusion_enorm.weight", "mtp_fusion.hnorm.weight": "fusion_hnorm.weight", "mtp_fusion.eh_proj.weight": "fusion_eh.weight",
    "mtp_fusion.gate": "fusion_gate0.weight", "mtp_fusion.gate1": "fusion_gate1.weight", "mtp_fusion.gate2": "fusion_gate2.weight",
    "logit_correction.hidden_norm.weight": "lc_hnorm.weight", "logit_correction.embed_norm.weight": "lc_enorm.weight",
    "logit_correction.gate_proj.weight": "lc_gate.weight", "logit_correction.up_proj.weight": "lc_up.weight",
    "logit_correction.down_proj.weight": "lc_down.weight", "logit_correction.out_proj.weight": "lc_out.weight",
    "logit_correction.slot_scale": "lc_slot_scale.weight",
    "confidence_head.proj.weight": "confidence.weight", "confidence_head.proj.bias": "confidence.bias",
}


class Shard:
    def __init__(self, path):
        self.data = np.memmap(path, np.uint8, "r")
        size = struct.unpack("<Q", self.data[:8].tobytes())[0]
        self.header = json.loads(self.data[8:8 + size].tobytes())
        self.header.pop("__metadata__", None)
        self.base = 8 + size
        self.used = set()

    def raw(self, name):
        entry = self.header[name]
        self.used.add(name)
        a, b = entry["data_offsets"]
        kind = {"BF16": np.uint16, "F8_E4M3": np.uint8, "I32": np.uint32, "I64": np.int64}[entry["dtype"]]
        return entry["dtype"], np.frombuffer(self.data[self.base + a:self.base + b].tobytes(), kind).reshape(entry["shape"])

    def bf16(self, name):
        kind, x = self.raw(name)
        assert kind == "BF16", (name, kind)
        return (x.astype(np.uint32) << 16).view(np.float32)

    def tensor(self, name):
        """float32 values of a BF16, block-scaled FP8 or group-scaled INT4 tensor"""
        if name in self.header:
            kind, x = self.raw(name)
            if kind == "BF16":
                return (x.astype(np.uint32) << 16).view(np.float32)
            assert kind == "F8_E4M3", (name, kind)
            code = np.arange(256)
            e, m = code >> 3 & 15, code & 7
            table = np.where(e == 0, m / 8 * 2.0**-6, (1 + m / 8) * 2.0**(e - 7.0)) * np.where(code & 128, -1, 1)
            assert not ((x & 127) == 127).any(), f"{name}: NaN"
            scale = self.bf16(name + "_scale")
            assert scale.shape == tuple(-(-n // 128) for n in x.shape), (name, scale.shape)
            return table.astype(np.float32)[x] * np.repeat(np.repeat(scale, 128, 0)[:x.shape[0]], 128, 1)[:, :x.shape[1]]
        # compressed-tensors pack-quantized: 8 values + 8 per word, lowest nibble first
        packed, scale = self.raw(name + "_packed")[1], self.bf16(name + "_scale")
        rows, cols = (int(n) for n in self.raw(name + "_shape")[1])
        x = (packed[..., None] >> (4 * np.arange(8, dtype=np.uint32)) & 15).astype(np.int8).reshape(rows, -1)[:, :cols] - 8
        assert scale.shape == (rows, -(-cols // 128)), (name, scale.shape)
        return x.astype(np.float32) * np.repeat(scale, 128, 1)[:, :cols]


def q8_0(x):
    out = []
    for part in np.array_split(x.reshape(-1, 32), max(1, x.size >> 24)):
        d = np.abs(part).max(1) / np.float32(127)
        q = np.rint(part * np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)[:, None].astype(np.float32)).astype(np.int8)
        block = np.empty((len(part), 34), np.uint8)
        block[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
        block[:, 2:] = q.view(np.uint8)
        out.append(block.tobytes())
    return b"".join(out)


def text(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def value(v):
    if isinstance(v, str):
        return struct.pack("<I", 8) + text(v)
    if isinstance(v, list):
        return struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
    return struct.pack("<II", 4, v)


def main():
    shard = Shard(sys.argv[1])
    prefix = "model.dfly_layers."
    tensors = {}
    for i in range(META["hy_v4_dfly.block_count"]):
        for src, dst in LAYER.items():
            tensors[f"blk.{i}.{dst}.weight"] = shard.tensor(f"{prefix}{i}.{src}")
        kv = shard.tensor(f"{prefix}{i}.self_attn.kv_b_proj.weight").reshape(HEADS, NOPE + VALUE, LATENT)
        tensors[f"blk.{i}.attn_k_b.weight"] = np.ascontiguousarray(kv[:, :NOPE].transpose(0, 2, 1))
        tensors[f"blk.{i}.attn_v_b.weight"] = np.ascontiguousarray(kv[:, NOPE:])
    for src, dst in GLOBAL.items():
        tensors[dst] = shard.tensor(prefix + src)
    tensors["confidence.weight"] = tensors["confidence.weight"].reshape(-1)
    # its lm_head is the target's head rounded to FP8 (every value within half a step): the drafter reads the target's
    left = set(shard.header) - shard.used - {prefix + "lm_head.weight", prefix + "lm_head.weight_scale"}
    assert not left, f"tensors not converted: {sorted(left)}"

    info, body, at = b"", [], 0
    for name, x in tensors.items():
        assert np.isfinite(x).all(), name
        data = q8_0(x) if x.ndim > 1 else x.astype("<f4").tobytes()
        data += bytes(-len(data) % 32)
        info += text(name) + struct.pack(f"<I{x.ndim}QIQ", x.ndim, *x.shape[::-1], 8 if x.ndim > 1 else 0, at)
        body.append(data)
        at += len(data)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(META)) + b"".join(text(k) + value(v) for k, v in META.items()) + info
    with open(sys.argv[2], "wb") as f:
        f.write(head + bytes(-len(head) % 32))
        f.writelines(body)
    print(f"{len(tensors)} tensors, {at / 1e6:.0f} MB")


main()
