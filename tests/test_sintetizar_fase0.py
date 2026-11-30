"""Regresión del lector JSONL de la síntesis fase 0 (``cargar_paddle``).

Contexto (auditoría jun 2026): el driver de PaddleOCR relanza el proceso si
revienta; un crash a MITAD de escritura deja una línea JSONL cortada
PERMANENTE (la reanudación de ``correr_paddle.py`` la salta y rehace la clave
appendeando — la línea rota queda en el archivo). ``cargar_paddle`` hacía
``json.loads`` sin guardia y moría justo en el paso final desatendido de la
síntesis. Este test fija el contrato: línea corrupta se SALTA, la versión
rehecha (posterior) gana, y sin meta la corrida se considera en curso (None).

El módulo vive en ``benchmark/fase0/`` (carpeta gitignorada), así que se carga
por ruta con ``importlib`` y la suite lo salta limpiamente si no está, igual
que ``test_metricas_fase0.py``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("rapidfuzz", reason="extra benchmark no instalado")
pytest.importorskip("numpy")

_RUTA = Path(__file__).resolve().parents[1] / "benchmark" / "fase0" / "sintetizar.py"
if not _RUTA.exists():
    pytest.skip("benchmark/fase0/sintetizar.py no está en este checkout",
                allow_module_level=True)

_spec = importlib.util.spec_from_file_location("sintetizar_fase0", _RUTA)
sintetizar = importlib.util.module_from_spec(_spec)
sys.modules["sintetizar_fase0"] = sintetizar
_spec.loader.exec_module(sintetizar)


def _escribir(tmp_path: Path, lineas: list[str], con_meta: bool = True) -> None:
    (tmp_path / "resultados_paddle_x.jsonl").write_text(
        "\n".join(lineas) + "\n", encoding="utf-8")
    if con_meta:
        (tmp_path / "resultados_paddle_x_meta.json").write_text("{}", encoding="utf-8")


def test_linea_cortada_se_salta_y_la_rehecha_gana(tmp_path, monkeypatch):
    monkeypatch.setattr(sintetizar, "AQUI", tmp_path)
    _escribir(tmp_path, [
        json.dumps({"clave": "a__limpia", "texto": "hola"}),
        '{"clave": "b__limpia", "texto": "trunc',          # crash a mitad de escritura
        json.dumps({"clave": "b__limpia", "texto": "completa"}),  # reanudación
    ])
    registros = sintetizar.cargar_paddle("x")
    assert registros is not None
    assert sorted(registros) == ["a__limpia", "b__limpia"]
    assert registros["b__limpia"]["texto"] == "completa"


def test_reanudacion_el_ultimo_gana(tmp_path, monkeypatch):
    monkeypatch.setattr(sintetizar, "AQUI", tmp_path)
    _escribir(tmp_path, [
        json.dumps({"clave": "a__limpia", "error": "murió"}),
        json.dumps({"clave": "a__limpia", "texto": "rehecha"}),
    ])
    registros = sintetizar.cargar_paddle("x")
    assert registros == {"a__limpia": {"clave": "a__limpia", "texto": "rehecha"}}


def test_sin_meta_devuelve_none(tmp_path, monkeypatch):
    monkeypatch.setattr(sintetizar, "AQUI", tmp_path)
    _escribir(tmp_path, [json.dumps({"clave": "a__limpia", "texto": "hola"})],
              con_meta=False)
    assert sintetizar.cargar_paddle("x") is None
