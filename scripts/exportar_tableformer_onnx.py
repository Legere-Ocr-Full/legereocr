"""Convierte TableFormer (IBM, docling-models) a tres ONNX para correr SIN torch en Legere.

Herramienta de DESARROLLO: necesita ``torch``, ``torchvision``, ``docling-ibm-models`` (MIT), ``safetensors`` y ``onnx``;
el tiempo de ejecución de Legere no usa nada de eso (solo ONNX Runtime + numpy). Los pesos son de
``docling-project/docling-models`` (licencia CDLA-Permissive-2.0, atribución en LICENSES/NOTICE) y se leen de un
``.safetensors`` (no es un pickle). Se verifica su sha256 contra el fijado aquí antes de abrirlo.

Salida (carpeta ``--salida``, por defecto ``modelos``):

* ``tableformer_<modo>_encoder.onnx``: imagen (1,3,448,448) -> ``mem_k``/``mem_v`` (claves/valores de la atención cruzada de
  cada capa del decodificador, ya proyectados) y ``bbox_enc`` (rasgos para el decodificador de cajas).
* ``tableformer_<modo>_paso.onnx``: UN paso del decodificador autorregresivo con caché de claves/valores como entrada y
  salida (``past_k``/``past_v`` -> ``new_k``/``new_v``): cuesta O(T) por paso en vez de reproyectar toda la secuencia.
* ``tableformer_<modo>_bbox.onnx``: decodificador de cajas por LOTE (todas las celdas de una vez).
* ``tableformer_<modo>.json``: vocabulario, normalización y sha256 de las fuentes.

Uso (venv con torch + docling-ibm-models; ``--extra`` agrega a sys.path un directorio con ``onnx``/``onnxscript``)::

    python scripts/exportar_tableformer_onnx.py --pesos RUTA/model_artifacts/tableformer/fast --modo fast --salida modelos

Los sha256 de los ONNX resultantes se fijan en ``legereocr/motores/descarga.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

# sha256 fijados de los pesos oficiales (docling-project/docling-models @ 2199320848bb9a8a519d22e4b528185a4f9a6f64)
SHA_PESOS = {
    "fast": "3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718",
    "accurate": "2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9",
}
SHA_CONFIG = {
    "fast": "dca6762508dddfae6d57d6cb4ef822c6000119dff0f3b6489db7413118c2622a",
    "accurate": "984e122ceb8ccf84d84c9d2882f6f2302a44b4f1e577babd6289892c36f3cffd",
}


def sha256_de(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while bloque := f.read(1 << 20):
            h.update(bloque)
    return h.hexdigest()


def construir_modulos(torch):
    nn = torch.nn
    F = torch.nn.functional

    class Codificador(nn.Module):
        """Imagen -> (mem_k, mem_v, bbox_enc). Replica el prefijo de ``TableModel04_rs.predict``."""

        def __init__(self, modelo):
            super().__init__()
            self.enc = modelo._encoder
            tt = modelo._tag_transformer
            self.filtro = tt._input_filter
            self.tag_enc = tt._encoder
            self.filtro_bbox = modelo._bbox_decoder._input_filter
            self.capas = tt._decoder.layers
            self.h = tt._n_heads

        def forward(self, imagen):
            enc_out = self.enc(imagen)                                         # (1,28,28,512)
            e = self.filtro(enc_out.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            b, d = e.shape[0], e.shape[-1]
            x = e.reshape(b, -1, d).permute(1, 0, 2)                           # (S,1,512)
            memoria = self.tag_enc(x)                                          # (S,1,512)
            ks, vs = [], []
            S = memoria.shape[0]
            hd = d // self.h
            for capa in self.capas:
                w = capa.multihead_attn.in_proj_weight
                bi = capa.multihead_attn.in_proj_bias
                k = F.linear(memoria[:, 0, :], w[d:2 * d], bi[d:2 * d])        # (S,512)
                v = F.linear(memoria[:, 0, :], w[2 * d:], bi[2 * d:])
                ks.append(k.reshape(S, self.h, hd).permute(1, 0, 2))           # (H,S,hd)
                vs.append(v.reshape(S, self.h, hd).permute(1, 0, 2))
            bb = self.filtro_bbox(enc_out.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            bb = bb.reshape(1, -1, bb.shape[-1])                               # (1,S,512)
            return torch.stack(ks), torch.stack(vs), bb

    class Paso(nn.Module):
        """Un paso del decodificador de etiquetas con caché de claves/valores de la autoatención."""

        def __init__(self, modelo):
            super().__init__()
            tt = modelo._tag_transformer
            self.emb = tt._embedding
            self.register_buffer("pe", tt._positional_encoding.pe[:, 0, :].clone())   # (1024,512)
            self.capas = tt._decoder.layers
            self.fc = tt._fc
            self.h = tt._n_heads

        def forward(self, token, pos, past_k, past_v, *mem):
            # token (1,) int64; pos (1,) int64; past_* (T,L,H,hd); mem = (k0, v0, k1, v1, ...) cada una (H,S,hd): una entrada por
            # capa y por tensor, porque indexar un tensor (L,H,S,hd) dentro del grafo COPIA 3 MB por paso (medido: 20 % del paso)
            d = self.pe.shape[1]
            hd = d // self.h
            x = self.emb(token) + self.pe[pos]                                  # (1,512)
            nk, nv = [], []
            esc = 1.0 / math.sqrt(hd)
            for i, capa in enumerate(self.capas):
                sa = capa.self_attn
                qkv = F.linear(x, sa.in_proj_weight, sa.in_proj_bias)           # (1,3d)
                q, k, v = qkv[:, :d], qkv[:, d:2 * d], qkv[:, 2 * d:]
                k = k.reshape(1, self.h, hd)
                v = v.reshape(1, self.h, hd)
                nk.append(k)
                nv.append(v)
                K = torch.cat([past_k[:, i], k], dim=0).permute(1, 0, 2)        # (H,T+1,hd)
                V = torch.cat([past_v[:, i], v], dim=0).permute(1, 0, 2)
                qh = q.reshape(1, self.h, hd).permute(1, 0, 2)                  # (H,1,hd)
                a = torch.softmax(torch.matmul(qh, K.transpose(1, 2)) * esc, dim=-1)
                o = torch.matmul(a, V).permute(1, 0, 2).reshape(1, d)
                o = F.linear(o, sa.out_proj.weight, sa.out_proj.bias)
                x = capa.norm1(x + o)
                ca = capa.multihead_attn
                q2 = F.linear(x, ca.in_proj_weight[:d], ca.in_proj_bias[:d]).reshape(1, self.h, hd).permute(1, 0, 2)
                a2 = torch.softmax(torch.matmul(q2, mem[2 * i].transpose(1, 2)) * esc, dim=-1)
                o2 = torch.matmul(a2, mem[2 * i + 1]).permute(1, 0, 2).reshape(1, d)
                o2 = F.linear(o2, ca.out_proj.weight, ca.out_proj.bias)
                x = capa.norm2(x + o2)
                f = capa.linear2(torch.relu(capa.linear1(x)))
                x = capa.norm3(x + f)
            logits = self.fc(x)                                                 # (1,V)
            return logits, x, torch.stack(nk, dim=1), torch.stack(nv, dim=1)    # new_*: (1,L,H,hd)

    class Cajas(nn.Module):
        """Decodificador de cajas en lote: (bbox_enc (1,S,512), tag_h (N,512)) -> (N,4) cx,cy,w,h en 0..1."""

        def __init__(self, modelo):
            super().__init__()
            self.bd = modelo._bbox_decoder

        def forward(self, bbox_enc, tag_h):
            bd = self.bd
            h = bd._init_hidden_state(bbox_enc, 1)                              # (1,512)
            awe, _ = bd._attention(bbox_enc, tag_h, h)                          # (N,512)
            gate = bd._sigmoid(bd._f_beta(h))
            awe = gate * awe
            h2 = awe * h
            return bd._bbox_embed(h2).sigmoid()

    return Codificador, Paso, Cajas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pesos", type=Path, required=True, help="carpeta con tableformer_<modo>.safetensors y tm_config.json")
    ap.add_argument("--modo", choices=["fast", "accurate"], default="fast")
    ap.add_argument("--salida", type=Path, default=Path("modelos"))
    ap.add_argument("--extra", default="", help="directorio con onnx/onnxscript para sys.path")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--int8", action="store_true", help="ademas genera tableformer_<modo>_paso_int8.onnx (INT8 dinamico de pesos, MatMul/Gemm por canal)")
    a = ap.parse_args()
    if a.extra:
        sys.path.insert(0, a.extra)
    import torch
    from docling_ibm_models.tableformer import common as c
    from docling_ibm_models.tableformer.data_management.tf_predictor import TFPredictor

    pesos = a.pesos / f"tableformer_{a.modo}.safetensors"
    cfg_ruta = a.pesos / "tm_config.json"
    for ruta, esperado in ((pesos, SHA_PESOS[a.modo]), (cfg_ruta, SHA_CONFIG[a.modo])):
        real = sha256_de(ruta)
        if real != esperado:
            sys.exit(f"sha256 de {ruta.name} no coincide con el fijado ({real[:12]} != {esperado[:12]}): no se abre")
    cfg = c.read_config(str(cfg_ruta))
    cfg["model"]["save_dir"] = str(a.pesos)
    torch.set_num_threads(4)
    pred = TFPredictor(cfg, "cpu", 4)
    modelo = pred._model.eval()
    Codificador, Paso, Cajas = construir_modulos(torch)
    enc, paso, cajas = Codificador(modelo).eval(), Paso(modelo).eval(), Cajas(modelo).eval()
    L = len(modelo._tag_transformer._decoder.layers)
    H = modelo._tag_transformer._n_heads
    d = cfg["model"]["hidden_dim"]
    hd = d // H
    lado = cfg["dataset"]["resized_image"]
    a.salida.mkdir(parents=True, exist_ok=True)
    base = a.salida / f"tableformer_{a.modo}"

    img = torch.randn(1, 3, lado, lado)
    with torch.no_grad():
        mk, mv, bb = enc(img)
        S = mk.shape[2]
        tok = torch.tensor([2])
        pos = torch.tensor([0])
        pk = torch.zeros(0, L, H, hd)
        pv = torch.zeros(0, L, H, hd)
        # la caché de entrada para el trazado: T=3 (dinámico)
        pk3, pv3 = torch.randn(3, L, H, hd), torch.randn(3, L, H, hd)
        th = torch.randn(7, d)

    kw = dict(opset_version=a.opset, dynamo=False, do_constant_folding=True)
    torch.onnx.export(enc, (img,), str(base) + "_encoder.onnx", input_names=["imagen"],
                      output_names=["mem_k", "mem_v", "bbox_enc"], **kw)
    mem = [t for i in range(L) for t in (mk[i], mv[i])]
    torch.onnx.export(paso, (tok, pos, pk3, pv3, *mem), str(base) + "_paso.onnx",
                      input_names=["token", "pos", "past_k", "past_v", *[f"mem_{x}{i}" for i in range(L) for x in "kv"]],
                      output_names=["logits", "oculto", "new_k", "new_v"],
                      dynamic_axes={"past_k": {0: "T"}, "past_v": {0: "T"}}, **kw)
    torch.onnx.export(cajas, (bb, th), str(base) + "_bbox.onnx", input_names=["bbox_enc", "tag_h"],
                      output_names=["cajas"], dynamic_axes={"tag_h": {0: "N"}, "cajas": {0: "N"}}, **kw)

    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for parte in ("paso",):          # encoder y cajas en INT8 degradan la secuencia/cajas (medido): solo el paso
            quantize_dynamic(str(base) + f"_{parte}.onnx", str(base) + f"_{parte}_int8.onnx", weight_type=QuantType.QInt8,
                             op_types_to_quantize=["MatMul", "Gemm"], per_channel=True, reduce_range=False)
    meta = {
        "modo": a.modo, "version": 1, "lado": lado, "capas_dec": L, "cabezas": H, "dim": d, "S": int(S),
        "max_pasos": int(cfg["predict"]["max_steps"]),
        "media": cfg["dataset"]["image_normalization"]["mean"], "std": cfg["dataset"]["image_normalization"]["std"],
        "vocabulario_tags": cfg["dataset_wordmap"]["word_map_tag"],
        "fuente": {"repo": "docling-project/docling-models", "revision": "2199320848bb9a8a519d22e4b528185a4f9a6f64",
                   "licencia_pesos": "CDLA-Permissive-2.0", "codigo": "docling-ibm-models (MIT)",
                   "sha256_pesos": SHA_PESOS[a.modo], "sha256_config": SHA_CONFIG[a.modo]},
        "sha256_onnx": {s: sha256_de(Path(str(base) + f"_{s}.onnx")) for s in ("encoder", "paso", "bbox")},
    }
    if a.int8:
        meta["sha256_onnx_int8"] = {"paso": sha256_de(Path(str(base) + "_paso_int8.onnx"))}
    Path(str(base) + ".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta["sha256_onnx"], indent=1))


if __name__ == "__main__":
    main()
