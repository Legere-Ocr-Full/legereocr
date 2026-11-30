"""Convierte offline los checkpoints Opus-MT tc-big a los ONNX que usa ``legereocr.traduccion``.

Solo desarrollo: necesita el extra ``traducir-conversion`` (optimum, torch, transformers), que NUNCA forma
parte de la ejecucion. Uso:

    python scripts/convertir_traduccion.py {es-en|en-es} --salida DIR [--checkpoint DIR_HF]

Sin ``--checkpoint`` descarga el checkpoint de Hugging Face a la revision fijada en el registro (HTTPS) y
verifica el sha256 del archivo de pesos ANTES de cargarlo (el es-en solo existe como pickle de PyTorch).
Escribe en DIR/<carpeta del par>: encoder_model.onnx, decoder_model_merged.onnx, sus versiones _int8,
source.spm, target.spm y vocab.json; al final compara el sha256 de cada uno con el registro. El export de
optimum no es determinista: si difieren, el resultado sirve igual, pero hay que ejecutar con
LEGERE_VERIFICAR_MODELOS=0 (o actualizar el registro tras validar con el banco). Alojar los ONNX
resultantes (para que la descarga con sha256 funcione) es decision del proyecto, no de este script.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legereocr.traduccion import modelos  # noqa: E402

PESOS = {  # archivo de pesos -> sha256 (LFS) en la revision fijada
    "es-en": ("pytorch_model.bin", "cbd1e70a"),
    "en-es": ("model.safetensors", "1cc0d454"),
}


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bajar(par, nombre: str, destino: Path) -> None:
    url = f"https://huggingface.co/Helsinki-NLP/{par.repo}/resolve/{par.revision}/{nombre}"
    destino.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(destino, "wb") as f:  # noqa: S310 (https fijo)
        shutil.copyfileobj(r, f)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("par", choices=sorted(modelos.PARES))
    ap.add_argument("--salida", required=True)
    ap.add_argument("--checkpoint", default=None, help="carpeta con el checkpoint HF ya descargado")
    a = ap.parse_args()
    par = modelos.PARES[a.par]
    salida = Path(a.salida) / par.carpeta
    salida.mkdir(parents=True, exist_ok=True)
    ck = Path(a.checkpoint) if a.checkpoint else salida / "_checkpoint"
    nombre_pesos, prefijo = PESOS[a.par]
    if not a.checkpoint:
        for n in ("config.json", "generation_config.json", "source.spm", "target.spm", "vocab.json",
                  "tokenizer_config.json", nombre_pesos):
            if not (ck / n).exists():
                print("descargando", n, flush=True)
                try:
                    bajar(par, n, ck / n)
                except Exception as e:  # generation_config/tokenizer_config pueden no existir
                    if n in (nombre_pesos, "config.json", "source.spm", "target.spm", "vocab.json"):
                        raise SystemExit(f"no se pudo bajar {n}: {e}")
    h = sha256(ck / nombre_pesos)
    if not h.startswith(prefijo):
        raise SystemExit(f"sha256 de {nombre_pesos} no coincide con el esperado ({prefijo}...): {h}. No se carga.")

    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from optimum.onnx import merge_decoders

    modelo = ORTModelForSeq2SeqLM.from_pretrained(str(ck), export=True, use_cache=True)
    modelo.save_pretrained(str(salida))
    for n in ("source.spm", "target.spm", "vocab.json"):
        shutil.copyfile(ck / n, salida / n)
    for n in ("encoder_model", "decoder_model", "decoder_with_past_model"):
        quantize_dynamic(str(salida / f"{n}.onnx"), str(salida / f"{n}_int8.onnx"),
                         weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"])
    merge_decoders(salida / "decoder_model_int8.onnx", salida / "decoder_with_past_model_int8.onnx",
                   save_path=salida / "decoder_model_merged_int8.onnx", strict=False)
    dif = 0
    for n, (_, esperado) in par.archivos.items():
        ruta = salida / n
        if not ruta.exists():
            print(f"FALTA {n}")
            dif += 1
            continue
        ok = sha256(ruta) == esperado
        dif += not ok
        print(f"{'ok       ' if ok else 'DISTINTO '}{n}")
    if dif:
        print("\nAlgun archivo difiere del registro (el export de optimum no es determinista). Valide con el banco y use "
              "LEGERE_VERIFICAR_MODELOS=0, o actualice el registro.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
