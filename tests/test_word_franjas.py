"""Franja de sección (relleno gris con texto) y renglones que se pisan, en la maqueta del Word."""
from __future__ import annotations

import numpy as np

from legereocr.salidas.maqueta import Parrafo, maquetar
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion


def _pagina(lineas, ancho=1000, alto=600):
    return Pagina(indice=0, ancho=ancho, alto=alto, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={"dpi_efectivo": 200})


def _linea(texto, caja):
    x0, y0, x1, y1 = caja
    n = len(texto.split())
    pals, ancho = [], (x1 - x0) / n
    for k, t in enumerate(texto.split()):
        pals.append(Palabra(t, (x0 + k * ancho, y0, x0 + (k + 1) * ancho - 4, y1), 0.99))
    return Linea(texto, caja, 0.99, pals)


def test_franja_gris_con_texto_sale_como_parrafo_con_relleno():
    img = np.full((600, 1000, 3), 255, np.uint8)
    img[100:140, 50:950] = 150                                   # relleno gris plano
    img[110:130, 400:600] = 20                                   # letras
    lineas = [_linea("RESUMEN DE SECCION", (400, 108, 600, 132)),
              _linea("texto normal del cuerpo aqui", (50, 300, 500, 324))]
    pag = _pagina(lineas)
    m = maquetar(pag, [], [], esc=0.5, imagen=img)
    con_fondo = [e for e in m.elementos if isinstance(e, Parrafo) and e.fondo]
    assert len(con_fondo) == 1 and "RESUMEN" in con_fondo[0].texto()
    assert con_fondo[0].fondo.upper() in {"969696"}
    assert con_fondo[0].alineacion == "centro"
    assert not any(e.fondo for e in m.elementos if isinstance(e, Parrafo) and "cuerpo" in e.texto())


def test_sin_franja_no_hay_relleno():
    img = np.full((600, 1000, 3), 255, np.uint8)
    pag = _pagina([_linea("solo texto", (50, 100, 300, 124))])
    m = maquetar(pag, [], [], esc=0.5, imagen=img)
    assert not any(getattr(e, "fondo", "") for e in m.elementos)


def test_renglones_con_cajas_que_se_pisan_no_se_funden():
    """Dos renglones con la caja del segundo montada sobre la del primero siguen siendo dos renglones."""
    a = _linea("primer renglon de la lista con varias palabras", (50, 100, 800, 140))
    b = _linea("segundo renglon de la lista con varias palabras", (50, 128, 800, 180))
    pag = _pagina([a, b])
    m = maquetar(pag, [], [], esc=0.5, imagen=None)
    textos = [e.texto() for e in m.elementos if isinstance(e, Parrafo)]
    assert not any("primer" in t and "segundo" in t and "\n" not in t for t in textos)
