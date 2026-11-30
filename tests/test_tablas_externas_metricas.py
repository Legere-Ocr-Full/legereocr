"""Métricas cell-F1/Jaccard sobre el HTML de bancos públicos de tablas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark" / "tablas" / "externos"))
from teds import cell_f1, jaccard_posiciones  # noqa: E402


def test_cell_f1_exacto_texto_y_celdas_vacias():
    gt = "<table><tbody><tr><td>A</td><td></td></tr><tr><td>B</td><td>C</td></tr></tbody></table>"
    assert cell_f1(gt, gt)["f1"] == 1.0
    mal = gt.replace(">B<", ">X<")
    r = cell_f1(mal, gt)
    assert r["aciertos"] == 2
    assert r["celdas_gt"] == 3
    assert abs(r["f1"] - 2 / 3) < 1e-12


def test_anclas_respetan_colspan_y_rowspan():
    gt = ("<table><tbody><tr><td colspan='2'>A</td><td>B</td></tr>"
          "<tr><td rowspan='2'>C</td><td>D</td><td>E</td></tr>"
          "<tr><td>F</td><td>G</td></tr></tbody></table>")
    assert cell_f1(gt, gt)["f1"] == 1.0
    assert jaccard_posiciones(gt, gt) == 1.0
    # Cambiar el texto de G solo puede alterar una celda, no desplazar sus anclas.
    r = cell_f1(gt.replace(">G<", ">X<"), gt)
    assert r["aciertos"] == 6
    assert r["celdas_gt"] == 7
