"""Concurrencia: cada prueba falla con el código anterior al arreglo y pasa con él."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("starlette")

from legereocr.servicio.cola import Gestor, Trabajo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

_VAR_MARCA = "LEGERE_PRUEBA_CAZA_TMP"


# ----------------------------------------------------------------- procesador falso (corre DENTRO del trabajador)

def procesar_con_temporal(tarea, estado):
    """Desborda una imagen a disco como ``pdf_transcrito``/``word`` con un documento largo y se queda trabajando."""
    from legereocr.almacen_imagenes import AlmacenImagenes

    almacen = AlmacenImagenes(presupuesto_bytes=0)
    almacen[0] = np.zeros((16, 16, 3), np.uint8)
    Path(os.environ[_VAR_MARCA]).write_text(almacen._dir.name, encoding="utf-8")
    time.sleep(60)
    return {"archivo": "resultado.json", "paginas": 1}


def _esperar(condicion, segundos: float = 30.0) -> bool:
    limite = time.monotonic() + segundos
    while time.monotonic() < limite:
        if condicion():
            return True
        time.sleep(0.05)
    return False


# ----------------------------------------------------------------- C1: temporales del trabajador al matarlo

@pytest.mark.parametrize("como", ["cancelar", "plazo"])
def test_c1_trabajador_muerto_no_deja_temporales_en_tmpdir(tmp_path, monkeypatch, como):
    """El gestor MATA al trabajador al cancelar o vencer el plazo: los ``.npy`` desbordados por ``AlmacenImagenes``
    (``cerrar()`` nunca corre) quedaban para siempre en el TEMP del sistema, fuera de la raíz del servicio."""
    marca = tmp_path / "marca.txt"
    monkeypatch.setenv(_VAR_MARCA, str(marca))
    cfg = Configuracion(trabajadores=1, tmp=str(tmp_path / "raiz"), precalentar=False,
                        plazo=(4 if como == "plazo" else 600))
    g = Gestor(cfg, procesador=f"{__name__}:procesar_con_temporal", iniciador=f"{falsos.__name__}:iniciar")
    try:
        assert g.iniciar(esperar=60)
        with g.reservar(1, 10) as r:
            ident, carpeta = g.nueva_carpeta()
            (carpeta / "entrada.png").write_bytes(falsos.cuerpo("ECO"))
            t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "entrada.png")
            r.confirmar([t])
        assert _esperar(lambda: marca.exists() and marca.read_text(encoding="utf-8"))
        temporal = Path(marca.read_text(encoding="utf-8"))
        assert temporal.is_dir()
        if como == "cancelar":
            g.cancelar(t.id)
        assert _esperar(lambda: t.estado in ("cancelado", "fallido"))
        # Windows suelta los archivos un instante después de morir el proceso
        assert _esperar(lambda: not temporal.exists(), 10), f"quedó {temporal}"
    finally:
        g.cerrar(gracia=0)


# ----------------------------------------------------------------- C2: LEGERE_BLAS_HILOS con dígitos no ASCII

@pytest.mark.parametrize("crudo", ["²", "٣", "¹⁰"])
def test_c2_blas_hilos_no_ascii_rige_el_defecto_y_no_tumba_el_arranque(monkeypatch, crudo):
    """``str.isdigit()`` acepta «²» o «٣», pero ``int()`` no siempre: ``_entorno_hijo`` lanzaba ValueError y NINGÚN
    trabajador arrancaba nunca (reintento con espera creciente para siempre). Una errata rige el defecto (1)."""
    from legereocr.servicio import cola

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("LEGERE_BLAS_HILOS", crudo)
    with cola._entorno_hijo():
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert "OPENBLAS_NUM_THREADS" not in os.environ
