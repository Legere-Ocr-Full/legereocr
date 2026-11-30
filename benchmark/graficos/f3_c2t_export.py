"""Exporta PP-Chart2Table a ONNX en dos grafos (visión+proyector; decodificador Qwen2 con caché) y la matriz de fichas.

    python -I benchmark/graficos/f3_c2t_export.py --modelo CARPETA_SAFETENSORS --salida CARPETA_ONNX
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    import torch
    from f3_chart2table import cargar_torch
    from transformers.cache_utils import DynamicCache
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    m = cargar_torch(a.modelo)
    L = m.model.language_model
    np.save(out / "fichas.npy", L.embed_tokens.weight.detach().numpy().astype(np.float32))

    class Vis(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            f = self.m.model.get_image_features(pixel_values)
            if isinstance(f, (list, tuple)):
                f = torch.cat(list(f), 0)
            return f.reshape(1, -1, f.shape[-1])

    nl = len(L.layers)

    class Dec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, inputs_embeds, attention_mask, position_ids, *past):
            cache = DynamicCache.from_legacy_cache(tuple((past[2 * i], past[2 * i + 1]) for i in range(nl)))
            o = self.m.model.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                            position_ids=position_ids, past_key_values=cache, use_cache=True)
            logits = self.m.lm_head(o.last_hidden_state[:, -1:, :])
            pk = o.past_key_values.to_legacy_cache() if hasattr(o.past_key_values, "to_legacy_cache") else o.past_key_values
            flat = [t for par in pk for t in par]
            return (logits, *flat)

    with torch.inference_mode():
        pv = torch.randn(1, 3, 1024, 1024)
        torch.onnx.export(Vis().eval(), (pv,), str(out / "vision.onnx"), input_names=["pixel_values"],
                          output_names=["imagen"], opset_version=17, dynamo=False)
        nh = L.config.num_attention_heads
        hd = L.config.hidden_size // nh
        emb = torch.randn(1, 5, L.config.hidden_size)
        past = [torch.randn(1, nh, 3, hd) for _ in range(2 * nl)]
        am = torch.zeros(1, 1, 5, 8)
        am[0, 0, :, 3:] = torch.triu(torch.full((5, 5), float("-inf")), 1)
        pos = torch.arange(3, 8)[None]
        ent = ["inputs_embeds", "attention_mask", "position_ids"] + [f"past_{i}_{k}" for i in range(nl) for k in ("k", "v")]
        sal = ["logits"] + [f"pres_{i}_{k}" for i in range(nl) for k in ("k", "v")]
        dyn = {"inputs_embeds": {1: "q"}, "attention_mask": {2: "q", 3: "tot"}, "position_ids": {1: "q"}}
        for n in ent[3:]:
            dyn[n] = {2: "pas"}
        for n in sal[1:]:
            dyn[n] = {2: "tot"}
        torch.onnx.export(Dec().eval(), (emb, am, pos, *past), str(out / "decoder.onnx"), input_names=ent,
                          output_names=sal, dynamic_axes=dyn, opset_version=17, dynamo=False)
    print("exportado", out)


if __name__ == "__main__":
    main()
