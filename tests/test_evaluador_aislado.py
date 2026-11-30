"""Evaluador de OmniDocBench aislado (benchmark/externos/evaluador_aislado.py): dos evaluaciones no se mezclan."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _cargar():
    spec = importlib.util.spec_from_file_location("evaluador_aislado", RAIZ / "benchmark" / "externos" / "evaluador_aislado.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def ev(tmp_path, monkeypatch):
    mod = _cargar()
    fuente = tmp_path / "fuente"
    (fuente / "src").mkdir(parents=True)
    (fuente / "src" / "cli.py").write_text("# evaluador falso", encoding="utf8")
    (fuente / "result").mkdir()
    (fuente / "result" / "ajeno_quick_match_metric_result.json").write_text('{"v": "ajeno"}', encoding="utf8")
    temporal = tmp_path / "tmp"
    temporal.mkdir()
    monkeypatch.setenv("LEGERE_OMNI_SRC", str(fuente))
    monkeypatch.setenv("LEGERE_OMNIEVAL_PY", str(tmp_path / "python.exe"))    # el ejecutor es falso: no se lanza
    monkeypatch.setattr("tempfile.tempdir", str(temporal))
    mod._temporal = temporal
    mod._fuente = fuente
    return mod


def _falso(valor, durante=None):
    """Evaluador falso: deja en ``result/`` el archivo de métricas de SU carpeta de predicciones."""
    def ejecutor(cmd, cwd, env):
        pred = [l for l in Path(cmd[-1]).read_text(encoding="utf8").splitlines() if l.startswith("PRED=")][0][5:]
        if durante:
            durante()
        res = Path(cwd) / "result"
        res.mkdir(exist_ok=True)
        (res / f"{Path(pred).name}_quick_match_metric_result.json").write_text(json.dumps({"v": valor}), encoding="utf8")
    return ejecutor


def test_carpeta_pred_unica_lleva_etiqueta_y_pid(ev, tmp_path):
    p = ev.carpeta_pred_unica(tmp_path, "base_pr")
    assert p.name == f"base_pr_{os.getpid()}" and p.parent == tmp_path


def test_metricas_por_nombre_exacto_no_por_comodin(ev, tmp_path):
    res = tmp_path / "r"
    res.mkdir()
    (res / "otra_quick_match_metric_result.json").write_text("{}", encoding="utf8")
    with pytest.raises(FileNotFoundError):
        ev.elegir_metricas(res, tmp_path / "mia")
    (res / "mia_quick_match_metric_result.json").write_text("{}", encoding="utf8")
    assert ev.elegir_metricas(res, tmp_path / "mia").name == "mia_quick_match_metric_result.json"


def test_dos_evaluaciones_anidadas_no_se_mezclan(ev, tmp_path):
    """A está a medio correr cuando B corre y termina entera: A debe seguir leyendo SUS métricas."""
    pa, pb = tmp_path / "pred_A", tmp_path / "pred_B"
    cfg = "PRED={PRED}\n"
    resultado_b = {}

    def correr_b():
        resultado_b.update(ev.correr(cfg, pb, ejecutor=_falso("B")))

    ra = ev.correr(cfg, pa, ejecutor=_falso("A", durante=correr_b))
    assert ra["v"] == "A" and resultado_b["v"] == "B"


def test_no_toca_la_fuente_y_limpia_su_copia(ev, tmp_path):
    antes = sorted(p.name for p in (ev._fuente / "result").iterdir())
    ev.correr("PRED={PRED}\n", tmp_path / "pred_X", ejecutor=_falso("X"), destino=tmp_path / "salida")
    assert sorted(p.name for p in (ev._fuente / "result").iterdir()) == antes
    assert list(ev._temporal.iterdir()) == []
    assert (tmp_path / "salida" / "pred_X_quick_match_metric_result.json").exists()


def test_limpia_la_copia_aunque_falle(ev, tmp_path):
    def roto(cmd, cwd, env):
        raise RuntimeError("fallo del evaluador")
    with pytest.raises(RuntimeError):
        ev.correr("PRED={PRED}\n", tmp_path / "pred_Y", ejecutor=roto)
    assert list(ev._temporal.iterdir()) == []


def test_cuenta_los_agotamientos_de_teds(ev, tmp_path):
    base = _falso("T")

    def con_timeouts(cmd, cwd, env):
        base(cmd, cwd, env)
        carpeta = Path(cwd) / "logs" / "timeout_inputs"
        carpeta.mkdir(parents=True)
        (carpeta / "teds_timeout_1.json").write_text("{}", encoding="utf8")
        (carpeta / "latex_to_text_2.json").write_text("{}", encoding="utf8")
    m = ev.correr("PRED={PRED}\n", tmp_path / "pred_T", ejecutor=con_timeouts)
    assert m["__teds_timeouts__"] == 1
