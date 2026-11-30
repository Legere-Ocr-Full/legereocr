"""``Legere.analizar_lote``: páginas de varios archivos en el pool, orden y errores aislados."""

import threading
import time

import pytest
from PIL import Image

from legereocr import Legere, ModelosFaltantesError
from legereocr.api import _pagina_error
from legereocr.tipos import Linea, Pagina, Transformacion


def _png(ruta, n):
    Image.new("RGB", (60 + n, 40), "white").save(ruta)
    return str(ruta)


def _pagina_falsa(cruda, **_):
    time.sleep(0.05)
    linea = Linea(texto=f"w{cruda.imagen.shape[1]}", caja=(0, 0, 10, 10), confianza=0.9, palabras=[])
    pag = Pagina(indice=cruda.indice, ancho=cruda.imagen.shape[1], alto=cruda.imagen.shape[0],
                 lineas=[linea], transformacion=Transformacion(), diagnostico={})
    pag.diagnostico["hilo"] = threading.get_ident()
    return pag


@pytest.fixture
def legere(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    lg = Legere(perfil="equilibrado", modelos_dir=tmp_path, workers=3)
    monkeypatch.setattr(lg, "_procesar_pagina", _pagina_falsa)
    yield lg
    lg.cerrar()


def test_orden_de_entrada_y_reparto_entre_workers(legere, tmp_path):
    rutas = [_png(tmp_path / f"i{n}.png", n) for n in range(9)]
    res = legere.analizar_lote(rutas)
    assert [r.ruta for r in res] == rutas and all(r.ok for r in res)
    assert [r.documento.paginas[0].ancho for r in res] == [60 + n for n in range(9)]
    hilos = {r.documento.paginas[0].diagnostico["hilo"] for r in res}
    assert len(hilos) > 1      # un bucle de analizar() usaría un solo hilo por archivo de 1 página


def test_error_de_un_archivo_no_tumba_el_lote(legere, tmp_path):
    buenas = [_png(tmp_path / f"b{n}.png", n) for n in range(3)]
    corrupta = tmp_path / "rota.png"
    corrupta.write_bytes(b"no es una imagen")
    rutas = [buenas[0], str(tmp_path / "no_existe.png"), buenas[1], str(corrupta), buenas[2]]
    res = legere.analizar_lote(rutas)
    assert [r.ruta for r in res] == rutas
    assert [r.ok for r in res] == [True, False, True, False, True]
    assert isinstance(res[1].error, Exception) and res[1].documento is None
    assert res[0].documento.ruta == buenas[0]


def test_iterar_lote_es_perezoso_y_lote_vacio(legere, tmp_path):
    assert legere.analizar_lote([]) == []
    rutas = [_png(tmp_path / f"c{n}.png", n) for n in range(2)]
    gen = legere.iterar_lote(rutas)
    assert next(gen).ruta == rutas[0]
    assert next(gen).ruta == rutas[1]
    with pytest.raises(StopIteration):
        next(gen)


def test_error_de_entorno_se_propaga(legere, tmp_path, monkeypatch):
    def sin_modelos(cruda, **_):
        raise ModelosFaltantesError("faltan")
    monkeypatch.setattr(legere, "_procesar_pagina", sin_modelos)
    # _procesar_pagina captura todo salvo estos errores: se propaga aunque sea de un archivo
    with pytest.raises(ModelosFaltantesError):
        legere.analizar_lote([_png(tmp_path / "x.png", 1)])


def test_paginas_multiples_de_un_tiff_van_al_mismo_documento(legere, tmp_path):
    ruta = tmp_path / "m.tif"
    imgs = [Image.new("RGB", (50 + k, 30), "white") for k in range(3)]
    imgs[0].save(ruta, save_all=True, append_images=imgs[1:])
    otra = _png(tmp_path / "o.png", 5)
    res = legere.analizar_lote([str(ruta), otra])
    assert [len(r.documento.paginas) for r in res] == [3, 1]
    assert [p.indice for p in res[0].documento.paginas] == [0, 1, 2]


def test_usa_pagina_error_import():
    assert _pagina_error(0, RuntimeError("x"), {}).diagnostico["error"].startswith("RuntimeError")
