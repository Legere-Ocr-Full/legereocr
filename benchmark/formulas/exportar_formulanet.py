r"""Exporta PP-FormulaNet_plus-{S,M,L} de Paddle a ONNX y escribe su vocabulario.

Se corre con el Python del venv de Paddle (``<venv-p2o>`` o ``venv_paddle_formula`` con ``paddle2onnx``
instalado desde una rueda), NO con el del repo. Los pesos (HF
``PaddlePaddle/PP-FormulaNet_plus-X``, Apache-2.0) están ya en la carpeta local de datos:

  <venv-p2o>\Scripts\python.exe -X utf8 benchmark\formulas\exportar_formulanet.py ^
      --pesos <descargas>\formulas_paddle\PP-FormulaNet_plus-M --salida CARPETA

Deja ``CARPETA\model.onnx`` (opset 16 pedido; paddle2onnx lo sube) y ``CARPETA\vocab.json`` (tokens por id y
los ids especiales, sacados del tokenizador de ``inference.yml``, que es el mismo en S, M y L)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def vocabulario(yml: Path) -> dict:
    import yaml
    t = yaml.safe_load(yml.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]["fast_tokenizer_file"]
    vocab = t["model"]["vocab"]
    tokens = [""] * (max(vocab.values()) + 1)
    for tok, i in vocab.items():
        tokens[i] = tok
    especiales = []
    for a in t["added_tokens"]:
        if a["id"] >= len(tokens):
            tokens.extend([""] * (a["id"] + 1 - len(tokens)))
        tokens[a["id"]] = a["content"]
        if a.get("special"):
            especiales.append(a["id"])
    return {"tokens": tokens, "especiales": sorted(especiales)}


def corregir_if(ruta: Path) -> int:
    """Arregla un defecto de paddle2onnx 2.1.0: en el bucle de generación, la rama ``else`` de un ``If``
    devuelve un escalar (rango 0) y la ``then`` un vector de 1 elemento; ONNX Runtime exige el mismo
    rango («OrtValue shape verification failed»). Se reemplaza el ``Identity`` de esa rama por un
    ``Reshape`` a [1] y se borran las formas declaradas de las salidas. Devuelve cuántos ``If`` tocó."""
    import onnx
    from onnx import TensorProto, helper
    modelo = onnx.load(str(ruta), load_external_data=False)
    tocados = 0

    def rec(g):
        nonlocal tocados
        for n in g.node:
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    rec(a.g)
            if n.op_type != "If":
                continue
            ramas = {a.name: a.g for a in n.attribute}
            e = ramas["else_branch"]
            if len(e.node) == 1 and e.node[0].op_type == "Identity" and len(e.output) == 1:
                e.initializer.append(helper.make_tensor("forma_uno", TensorProto.INT64, [1], [1]))
                e.node[0].op_type = "Reshape"
                e.node[0].input.append("forma_uno")
                for rama in ramas.values():
                    for o in rama.output:
                        o.type.tensor_type.ClearField("shape")
                tocados += 1
    rec(modelo.graph)
    onnx.save(modelo, str(ruta))
    return tocados


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    pesos, salida = Path(a.pesos), Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    exe = Path(sys.executable).with_name("paddle2onnx.exe")
    subprocess.run([str(exe), "--model_dir", str(pesos), "--model_filename", "inference.json",
                    "--params_filename", "inference.pdiparams", "--save_file", str(salida / "model.onnx"),
                    "--opset_version", "16"], check=True)
    print("If corregidos:", corregir_if(salida / "model.onnx"))
    (salida / "vocab.json").write_text(json.dumps(vocabulario(pesos / "inference.yml"), ensure_ascii=False),
                                       encoding="utf-8")
    print("listo:", salida)


if __name__ == "__main__":
    main()
