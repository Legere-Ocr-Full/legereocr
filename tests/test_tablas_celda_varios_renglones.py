"""Una celda de varios renglones no se parte fila por fila por la rejilla de alineación.

Caso: una tabla con borde y reglas verticales pero sin reglas entre filas, donde una celda guarda un código escrito
en cinco renglones y otras columnas llevan párrafos cuyos renglones quedan a medio paso de los del código. SLANet
cuenta bien las columnas (9); el texto, que solo ve 2 grupos separados por hueco, las cuenta de menos y su rejilla
(una fila por renglón visual) repartía el código en cinco filas. Ahora, si SLANet cuenta el doble o más de columnas
que el texto, la rejilla por alineación no se ofrece y manda el acuerdo con las líneas reales.

Todo sintético (PyMuPDF), número de contrato ficticio 202600000926.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pymupdf = pytest.importorskip("pymupdf")

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
_ARCHIVOS = ("pp_doclayout_s.onnx", "slanet_plus.onnx",
             "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx")
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / nombre).exists() for nombre in _ARCHIVOS),
    reason="modelos de tablas u OCR no descargados")

_PASO = 7.9
_TAM = 4.7
_COLS = [28, 108, 185, 220, 270, 305, 375, 425, 475, 558]
_ENCAB = ["Codigo", "Descripcion", "Detalle", "Fuente", "Area", "Unidad", "Concepto", "Estado", "Valor"]
_PALABRAS = ("servicio apoyo gestion plan trabajo informe entrega revision control meta proyecto programa "
             "sistema registro acta soporte area equipo seguimiento").split()
_CODIGO = ["2.4.1.03.01.777.11.05.05", ".05-17.04.55-11-", "3.1.2.0.00-17-1717-",
           "1717051-171705102-", "202600000926"]


def _parrafo(n: int, ancho: float, semilla: int) -> list[str]:
    lineas, i = [], semilla
    while len(lineas) < n:
        linea = ""
        while True:
            prueba = (linea + " " + _PALABRAS[i % len(_PALABRAS)]).strip()
            if pymupdf.get_text_length(prueba, fontsize=_TAM) > ancho - 4:
                break
            linea, i = prueba, i + 1
        lineas.append(linea)
    return lineas


def _pdf(ruta: Path) -> Path:
    """Borde y reglas verticales (sin reglas entre filas); código en 5 renglones; párrafos a medio paso."""
    doc = pymupdf.open()
    pag = doc.new_page(width=612, height=792)
    y0, y1, y2 = 392.0, 415.0, 640.0
    for k in range(len(_COLS) - 1):
        for a, b in ((y0, y1), (y1, y2)):
            pag.draw_rect(pymupdf.Rect(_COLS[k], a, _COLS[k + 1], b), color=(0, 0, 0), width=0.7)
        pag.insert_text((_COLS[k] + 2, y0 + 14), _ENCAB[k], fontsize=_TAM)
    contenido = {0: _CODIGO, 1: _parrafo(26, _COLS[2] - _COLS[1], 0),
                 6: _parrafo(28, _COLS[7] - _COLS[6], 7), 8: ["$ 1.000.000"]}
    for col, lineas in contenido.items():
        for j, texto in enumerate(lineas):
            y = y1 + 8 + j * _PASO + (_PASO / 2 if col in (1, 6) else 0)
            pag.insert_text((_COLS[col] + 2, y), texto, fontsize=_TAM)
    doc.save(str(ruta))
    return ruta


@pytest.mark.slow
@requiere_modelos
def test_celda_de_varios_renglones_queda_entera(tmp_path):
    from legereocr import Legere

    pdf = _pdf(tmp_path / "celda.pdf")
    pagina = Legere(perfil="equilibrado", modelos_dir=MODELOS).analizar(pdf, tablas=True).paginas[0]
    assert len(pagina.tablas) == 1
    tabla = pagina.tablas[0]
    con_codigo = [c for c in tabla.celdas if "2.4.1.03" in c.texto]
    assert len(con_codigo) == 1
    texto = con_codigo[0].texto
    for renglon in _CODIGO:
        assert renglon in texto, f"el renglón {renglon!r} quedó fuera de la celda: {texto!r}"
    assert tabla.n_filas <= 3                 # encabezado + cuerpo, no una fila por renglón
    assert tabla.verificacion.get("rejilla") != "alineacion"
