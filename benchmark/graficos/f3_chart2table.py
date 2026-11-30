"""PP-Chart2Table (arquitectura GOT-OCR2: SAM-ViT 1024 px + Qwen2 de 24 capas) sin Paddle (F3, H4).

Los pesos safetensors de PaddleX cargan tal cual en ``GotOcr2ForConditionalGeneration`` de transformers. Se corre con
el python del venv de exportación, con -I y bajo con_tope.py:

    python -I benchmark/graficos/f3_chart2table.py --modelo CARPETA_SAFETENSORS --banco CARPETA --n 60 \
        --salida cache/c2t_torch.json [--backend torch|ort --onnx CARPETA_ONNX]

``torch`` es la referencia (calidad, sin Paddle); ``ort`` corre el mismo modelo exportado en ONNX Runtime CPU.
Prompt y preproceso: los de PaddleX (``GOT_ocr_2_0.py``): 256 fichas de imagen, "Chart to table", 1024x1024 bicúbico,
media/desv. de CLIP. Salida: id -> {texto, segundos}; se reanuda.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

SISTEMA = "You should follow the instructions carefully and explain your answers in detail."


def cargar_torch(ruta: str):
    import torch
    from safetensors.torch import load_file
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration
    cfg = json.loads((Path(ruta) / "config.json").read_text(encoding="utf8"))
    vc, tc = dict(cfg["vision_config"]), dict(cfg["text_config"])
    for d in (vc, tc):
        d.pop("auto_map", None)
        d.pop("architectures", None)
    tc["model_type"] = "qwen2"
    tc["rope_theta"] = tc.pop("rope_parameters", {}).get("rope_theta", 1000000.0)   # transformers 4.x lo quiere plano
    conf = GotOcr2Config(vision_config=vc, text_config=tc, image_token_index=cfg["image_token_index"],
                         image_seq_length=cfg["image_seq_length"], tie_word_embeddings=True)
    m = GotOcr2ForConditionalGeneration(conf)
    sd = load_file(str(Path(ruta) / "model.safetensors"))
    faltan, sobran = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    print("faltan", faltan, "sobran", sobran)
    with torch.no_grad():   # las fichas van atadas: el safetensors solo trae lm_head
        m.model.language_model.embed_tokens.weight.copy_(m.lm_head.weight)
    m.lm_head.weight = m.model.language_model.embed_tokens.weight
    return m.eval().to(torch.float32)


def entrada(img_rgb, tok):
    """img_rgb: PIL RGB. Devuelve (pixel_values[1,3,1024,1024] float32, input_ids[1,L])."""
    from PIL import Image
    im = img_rgb.resize((1024, 1024), Image.BICUBIC)
    a = np.asarray(im, np.float32) / 255.0
    a = (a - np.array([0.48145466, 0.4578275, 0.40821073], np.float32)) / np.array(
        [0.26862954, 0.26130258, 0.27577711], np.float32)
    pv = a.transpose(2, 0, 1)[None].astype(np.float32)
    texto = (f"<|im_start|>system\n{SISTEMA}<|im_end|><|im_start|>user\n<img>" + "<imgpad>" * 256 +
             "</img>\nChart to table<|im_end|><|im_start|>assistant\n")
    ids = tok(texto, return_tensors="np")["input_ids"]
    return pv, ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--banco", required=True)
    ap.add_argument("--cada", type=int, default=1)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--backend", default="torch", choices=("torch", "ort"))
    ap.add_argument("--onnx", default=None)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.modelo)
    if a.backend == "torch":
        import torch
        torch.set_num_threads(a.hilos)
        modelo = cargar_torch(a.modelo)
        gen = lambda pv, ids: _gen_torch(modelo, pv, ids, tok, a.max_tokens)       # noqa: E731
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from f3_c2t_ort import GenOrt
        g = GenOrt(a.onnx, a.hilos)
        gen = lambda pv, ids: g.generar(pv, ids, tok, a.max_tokens)                # noqa: E731
    banco = json.loads((Path(a.banco) / "verdad.json").read_text(encoding="utf8"))
    sel = [e for i, e in enumerate(banco) if i % a.cada == 0][: a.n]
    sal = Path(a.salida)
    sal.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(sal.read_text(encoding="utf8")) if sal.exists() else {}
    for e in sel:
        if e["id"] in out:
            continue
        img = Image.open(Path(a.banco) / e["archivo"]).convert("RGB")
        t0 = time.perf_counter()
        pv, ids = entrada(img, tok)
        txt = gen(pv, ids)
        out[e["id"]] = {"texto": txt, "segundos": round(time.perf_counter() - t0, 2)}
        sal.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")
        print(e["id"], out[e["id"]]["segundos"], flush=True)


def _gen_torch(modelo, pv, ids, tok, max_tokens):
    import torch
    with torch.inference_mode():
        r = modelo.generate(input_ids=torch.from_numpy(ids), pixel_values=torch.from_numpy(pv),
                            max_new_tokens=max_tokens, do_sample=False, eos_token_id=[151643, 151645],
                            pad_token_id=151643)
    return tok.decode(r[0, ids.shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    main()
