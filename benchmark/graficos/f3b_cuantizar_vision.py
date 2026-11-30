"""Cuantiza los pesos de la visión (SAM-ViT) de PP-Chart2Table: MatMulNBits 8/4 bits o INT8 dinámico (F3b, H2).

    python -I benchmark/graficos/f3b_cuantizar_vision.py --onnx CARPETA_ONNX --modo nbits8|nbits4|dinamico --salida VISION.onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--modo", required=True, choices=("nbits8", "nbits4", "dinamico"))
    ap.add_argument("--bloque", type=int, default=64)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    import onnx
    src = Path(a.onnx) / "vision.onnx"
    out = Path(a.salida)
    if a.modo == "dinamico":
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(src), str(out), weight_type=QuantType.QInt8)
    else:
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
        m = onnx.load(str(src))
        cfg = DefaultWeightOnlyQuantConfig(block_size=a.bloque, is_symmetric=True, bits=8 if a.modo == "nbits8" else 4,
                                           accuracy_level=4)
        q = MatMulNBitsQuantizer(m, algo_config=cfg)
        q.process()
        onnx.save_model(q.model.model, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=out.name + ".data")
        print("MatMulNBits:", sum(1 for n in q.model.model.graph.node if n.op_type == "MatMulNBits"))
    print("listo", out)


if __name__ == "__main__":
    main()
