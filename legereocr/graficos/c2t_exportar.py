"""Exporta PP-Chart2Table (safetensors oficiales) a los grafos ONNX que lee ``chart2table`` (solo al instalar).

Necesita ``torch`` y ``transformers`` (extra ``graficos-modelo``) y el paquete ``onnx``, y unos 12 GB de memoria (bajo un tope de 8 GB el mmap de los pesos falla); NADA de esto se usa en
la lectura de gráficos. Arquitectura GOT-OCR2 (SAM-ViT 1024 px + Qwen2 de 24 capas): los pesos de PaddleX cargan
tal cual en ``GotOcr2ForConditionalGeneration``. Dos grafos (visión+proyector; decodificador con caché K/V) y la
matriz de fichas; el decodificador se cuantiza solo en pesos (``MatMulNBits`` 4 bits, bloque 32) con la
herramienta pública de ORT (36.6 -> 19.7 s por gráfico sin bajar la calidad: benchmark/graficos/RESULTADOS-f3b-oct21.md).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

BITS = 4
BLOQUE = 32


def cargar_torch(ruta: str | Path):
    import torch
    from safetensors.torch import load_file
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration

    ruta = Path(ruta)
    cfg = json.loads((ruta / "config.json").read_text(encoding="utf8"))
    vc, tc = dict(cfg["vision_config"]), dict(cfg["text_config"])
    for d in (vc, tc):
        d.pop("auto_map", None)
        d.pop("architectures", None)
    tc["model_type"] = "qwen2"
    tc["rope_theta"] = tc.pop("rope_parameters", {}).get("rope_theta", 1000000.0)
    conf = GotOcr2Config(vision_config=vc, text_config=tc, image_token_index=cfg["image_token_index"],
                         image_seq_length=cfg["image_seq_length"], tie_word_embeddings=True)
    m = GotOcr2ForConditionalGeneration(conf)
    sd = load_file(str(ruta / "model.safetensors"))
    for k in list(sd):
        sd[k] = sd[k].float()
    m.load_state_dict(sd, strict=False)
    del sd                   # los pesos viven una sola vez en memoria (el export ya pasa de 5 GB)
    with torch.no_grad():   # las fichas van atadas: el safetensors solo trae lm_head
        m.model.language_model.embed_tokens.weight.copy_(m.lm_head.weight)
    m.lm_head.weight = m.model.language_model.embed_tokens.weight
    return m.eval().to(torch.float32)


def exportar(fuente: str | Path, salida: str | Path) -> None:
    """``vision.onnx``, ``decoder.onnx`` (fp32) y ``fichas.npy`` en ``salida``."""
    import torch
    from transformers.cache_utils import DynamicCache

    out = Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    m = cargar_torch(fuente)
    lm = m.model.language_model
    np.save(out / "fichas.npy", lm.embed_tokens.weight.detach().numpy().astype(np.float32))
    nl = len(lm.layers)

    class Vis(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            f = self.m.model.get_image_features(pixel_values)
            if isinstance(f, (list, tuple)):
                f = torch.cat(list(f), 0)
            return f.reshape(1, -1, f.shape[-1])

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
            return (logits, *[t for par in pk for t in par])

    with torch.inference_mode():
        torch.onnx.export(Vis().eval(), (torch.randn(1, 3, 1024, 1024),), str(out / "vision.onnx"),
                          input_names=["pixel_values"], output_names=["imagen"], opset_version=17, dynamo=False)
        nh = lm.config.num_attention_heads
        hd = lm.config.hidden_size // nh
        emb = torch.randn(1, 5, lm.config.hidden_size)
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


def cuantizar(fp32: str | Path, salida: str | Path) -> int:
    """Copia visión y fichas y cuantiza el decodificador a ``MatMulNBits`` (4 bits, bloque 32, asimétrico).
    Devuelve cuántos ``MatMulNBits`` quedaron."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer

    src, out = Path(fp32), Path(salida)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("vision.onnx", "fichas.npy"):
        if not (out / f).exists():
            shutil.copy2(src / f, out / f)
    m = onnx.load(str(src / "decoder.onnx"))
    cfg = DefaultWeightOnlyQuantConfig(block_size=BLOQUE, is_symmetric=False, bits=BITS, accuracy_level=None)
    q = MatMulNBitsQuantizer(m, algo_config=cfg)
    q.process()
    onnx.save_model(q.model.model, str(out / "decoder.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="decoder.onnx.data")
    return sum(1 for nd in q.model.model.graph.node if nd.op_type == "MatMulNBits")
