"""Cuantiza SOLO los pesos del decodificador Qwen2 de PP-Chart2Table con la herramienta pública de ORT (MatMulNBits).

    python -I benchmark/graficos/f3b_cuantizar.py --onnx CARPETA_ONNX --bits 4 --bloque 32 --salida CARPETA_SALIDA
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--bloque", type=int, default=32)
    ap.add_argument("--nivel", type=int, default=0, help="accuracy_level de MatMulNBits (0 = sin fijar; 4 = int8)")
    ap.add_argument("--simetrico", action="store_true")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    src = Path(a.onnx)
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("vision.onnx", "fichas.npy"):
        if not (out / f).exists():
            shutil.copy2(src / f, out / f)
    m = onnx.load(str(src / "decoder.onnx"))
    cfg = DefaultWeightOnlyQuantConfig(block_size=a.bloque, is_symmetric=a.simetrico, bits=a.bits,
                                       accuracy_level=a.nivel or None)
    q = MatMulNBitsQuantizer(m, algo_config=cfg)
    q.process()
    onnx.save_model(q.model.model, str(out / "decoder.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="decoder.onnx.data")
    n = sum(1 for nd in q.model.model.graph.node if nd.op_type == "MatMulNBits")
    print("MatMulNBits:", n, "-> listo", out)


if __name__ == "__main__":
    main()
