"""把 Anticipatory Music Transformer（GPT-2 架構，Apache 2.0）的 safetensors 轉成 llama.cpp 能跑的 GGUF。

模型用了 `scale_attn_by_inverse_layer_idx`：第 i 層的注意力分數要再除以 (i+1)。llama.cpp 的 gpt2 沒有這個選項，
所以直接把 query 的權重與偏置除以 (i+1)，數學上完全相同。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DTYPES = {"F32": np.float32, "F16": np.float16}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """用 memmap 讀，不把整個檔載入記憶體。"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, info in head.items():
        if name == "__metadata__" or info["dtype"] not in DTYPES:
            continue
        a, b = info["data_offsets"]
        out[name] = mm[a:b].view(DTYPES[info["dtype"]]).reshape(info["shape"])
    return out


NAMES = {
    "ln_1": "attn_norm", "ln_2": "ffn_norm", "attn.c_attn": "attn_qkv", "attn.c_proj": "attn_output",
    "mlp.c_fc": "ffn_up", "mlp.c_proj": "ffn_down",
}


def convert(model_dir: Path, out_path: Path) -> Path:
    import gguf

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tensors = {k.removeprefix("transformer."): v for k, v in read_safetensors(model_dir / "model.safetensors").items()}
    n_layer, n_embd, n_vocab = cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"]
    w = gguf.GGUFWriter(str(out_path), "gpt2", use_temp_file=True)  # 記憶體不夠時不必把整個模型放進去
    w.add_name("anticipatory-music-transformer")
    w.add_license("apache-2.0")
    w.add_block_count(n_layer)
    w.add_context_length(cfg["n_positions"])
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(4 * n_embd)
    w.add_head_count(cfg["n_head"])
    w.add_layer_norm_eps(cfg["layer_norm_epsilon"])
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    # 詞彙表只是佔位：我們直接收送 token 編號，不經過文字
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list([f"m{i}" for i in range(n_vocab)])
    w.add_token_types([gguf.TokenType.NORMAL] * n_vocab)
    w.add_token_merges(["m 0"])
    w.add_bos_token_id(55026)
    w.add_eos_token_id(55029)
    w.add_add_bos_token(False)

    w.add_tensor("token_embd.weight", np.asarray(tensors["wte.weight"], np.float16))
    w.add_tensor("position_embd.weight", np.asarray(tensors["wpe.weight"], np.float32))
    w.add_tensor("output_norm.weight", np.asarray(tensors["ln_f.weight"], np.float32))
    w.add_tensor("output_norm.bias", np.asarray(tensors["ln_f.bias"], np.float32))
    for i in range(n_layer):
        for src, dst in NAMES.items():
            for part in ("weight", "bias"):
                x = np.array(tensors[f"h.{i}.{src}.{part}"], np.float32)
                if src == "attn.c_attn" and cfg.get("scale_attn_by_inverse_layer_idx"):
                    x[..., :n_embd] /= i + 1  # Conv1D：最後一維依序是 q、k、v
                if part == "weight" and x.ndim == 2:
                    x = np.ascontiguousarray(x.T).astype(np.float16)
                w.add_tensor(f"blk.{i}.{dst}.{part}", x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out_path


if __name__ == "__main__":
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])))
