"""Tests de legereocr.tablas: rejilla de tokens, cruce, registros, verificación y e2e.

Tres niveles:

* puros (sin modelos): el decodificador de tokens HTML → rejilla con spans, el
  cruce geométrico palabras↔celdas, los encabezados/registros, la verificación
  por clustering y las serializaciones de ``Tabla``.
* carga perezosa: importar ``legereocr`` no importa ``legereocr.tablas``, e
  importar ``legereocr.tablas`` no crea ninguna sesión ONNX (subprocesos).
* e2e (``slow`` + skip sin modelos): página sintética con tabla → pipeline
  real → ``extraer_tablas`` → registros correctos.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from legereocr.tablas import Celda, Tabla
from legereocr.tablas.cruce import (PalabraEnTabla, asignar_a_celdas,
                                    palabras_en_region, texto_de_celda)
from legereocr.tablas.estructura import _rejilla_desde_tokens
from legereocr.tablas.registros import (confianza_de_celda, construir_registros,
                                        nombres_de_columnas)
from legereocr.tablas.verificacion import contar_columnas, contar_filas, verificar
from legereocr.tipos import Linea, Palabra

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_TABLAS = ("pp_doclayout_s.onnx", "slanet_plus.onnx",
                    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx")
requiere_modelos_tablas = pytest.mark.skipif(
    not all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_TABLAS),
    reason="modelos de tablas u OCR no descargados")


# --------------------------- rejilla desde tokens ---------------------------

def test_rejilla_simple_2x2():
    tokens = ["<tr>", "<td></td>", "<td></td>", "</tr>",
              "<tr>", "<td></td>", "<td></td>", "</tr>"]
    celdas = _rejilla_desde_tokens(tokens)
    assert [(c.fila, c.columna) for c in celdas] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(c.rowspan == 1 and c.colspan == 1 for c in celdas)


def test_rejilla_thead_marca_encabezados():
    tokens = ["<thead>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
              "<tbody>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</tbody>"]
    celdas = _rejilla_desde_tokens(tokens)
    assert [c.es_encabezado for c in celdas] == [True, True, False, False]


def test_rejilla_colspan_y_rowspan_ocupan():
    # Fila 0: celda colspan=2; fila 1: celda rowspan=2 en col 0 + una normal;
    # fila 2: la col 0 está ocupada por el rowspan → la celda cae en col 1.
    tokens = ["<tr>", "<td", ' colspan="2"', ">", "</td>", "</tr>",
              "<tr>", "<td", ' rowspan="2"', ">", "</td>", "<td></td>", "</tr>",
              "<tr>", "<td></td>", "</tr>"]
    celdas = _rejilla_desde_tokens(tokens)
    assert (celdas[0].fila, celdas[0].columna, celdas[0].colspan) == (0, 0, 2)
    assert (celdas[1].fila, celdas[1].columna, celdas[1].rowspan) == (1, 0, 2)
    assert (celdas[2].fila, celdas[2].columna) == (1, 1)
    assert (celdas[3].fila, celdas[3].columna) == (2, 1)   # col 0 ocupada


def test_rejilla_td_sin_fila_se_ignora():
    # Un td antes de cualquier <tr> es estructura corrupta: no debe crashear.
    assert _rejilla_desde_tokens(["<td></td>", "<tr>", "<td></td>", "</tr>"]) \
        == _rejilla_desde_tokens(["<tr>", "<td></td>", "</tr>"])


def test_rejilla_td_descartado_consume_su_bbox():
    """Regresión: el td corrupto (antes de <tr>) consume su (caja, conf) — un
    zip externo corría TODOS los bboxes siguientes una posición."""
    datos = [((1, 1, 2, 2), 0.5), ((3, 3, 4, 4), 0.9)]
    celdas = _rejilla_desde_tokens(["<td></td>", "<tr>", "<td></td>", "</tr>"],
                                   datos)
    assert len(celdas) == 1
    assert celdas[0].caja == (3, 3, 4, 4)        # el SEGUNDO dato, no el primero
    assert celdas[0].confianza == 0.9


# ----------------------------------- cruce -----------------------------------

def _linea(texto, caja, conf=0.9, palabras=None):
    return Linea(texto=texto, caja=caja, confianza=conf,
                 palabras=palabras if palabras is not None else [])


def test_palabras_en_region_filtra_por_centro():
    lineas = [
        _linea("dentro", (10, 10, 50, 20),
               palabras=[Palabra("dentro", (10, 10, 50, 20), 0.9)]),
        _linea("fuera", (10, 200, 50, 210),
               palabras=[Palabra("fuera", (10, 200, 50, 210), 0.9)]),
    ]
    dentro = palabras_en_region(lineas, (0, 0, 100, 100))
    assert [p.texto for p in dentro] == ["dentro"]


def test_palabras_en_region_linea_sin_palabras_participa_entera():
    lineas = [_linea("todo junto", (10, 10, 90, 22))]
    dentro = palabras_en_region(lineas, (0, 0, 100, 100))
    assert [p.texto for p in dentro] == ["todo junto"]
    assert dentro[0].confianza == 0.9


def test_asignar_a_celdas_contencion_y_cercania():
    cajas = [(0, 0, 50, 30), (50, 0, 100, 30)]
    palabras = [
        PalabraEnTabla("a", (10, 10, 20, 20), 0.9, 0),    # dentro de celda 0
        PalabraEnTabla("b", (60, 10, 70, 20), 0.8, 0),    # dentro de celda 1
        # centro (52, 32) fuera de ambas pero pegado a la celda 1: rescate.
        PalabraEnTabla("c", (47, 29, 57, 35), 0.7, 1),
        # lejos de todo: suelta.
        PalabraEnTabla("z", (400, 400, 420, 410), 0.6, 2),
    ]
    por_celda, sueltas = asignar_a_celdas(palabras, cajas)
    assert [p.texto for p in por_celda[0]] == ["a"]
    assert sorted(p.texto for p in por_celda[1]) == ["b", "c"]
    assert [p.texto for p in sueltas] == ["z"]


def test_asignar_sin_celdas_todo_suelto():
    palabras = [PalabraEnTabla("a", (0, 0, 5, 5), 0.9, 0)]
    por_celda, sueltas = asignar_a_celdas(palabras, [])
    assert por_celda == [] and [p.texto for p in sueltas] == ["a"]


def test_texto_de_celda_ordena_y_toma_min():
    palabras = [
        PalabraEnTabla("mundo", (40, 0, 60, 10), 0.95, 0),
        PalabraEnTabla("hola", (0, 0, 30, 10), 0.80, 0),
        PalabraEnTabla("segunda", (0, 20, 30, 30), 0.90, 1),
    ]
    palabras.sort(key=lambda p: (p.linea_idx, p.caja[0]))   # contrato del cruce
    texto, conf = texto_de_celda(palabras)
    assert texto == "hola mundo segunda"
    assert conf == 0.80
    assert texto_de_celda([]) == ("", None)


# --------------------------------- registros ---------------------------------

def _celda_estructura(fila, col, rowspan=1, colspan=1, encabezado=False):
    from legereocr.tablas.estructura import CeldaEstructura
    return CeldaEstructura(fila=fila, columna=col, rowspan=rowspan,
                           colspan=colspan, es_encabezado=encabezado,
                           confianza=0.99)


def test_nombres_de_columnas_primera_fila_sin_thead():
    celdas = [_celda_estructura(0, 0), _celda_estructura(0, 1),
              _celda_estructura(1, 0), _celda_estructura(1, 1)]
    encabezados, filas_enc = nombres_de_columnas(celdas, ["A", "B", "1", "2"], 2)
    assert encabezados == ["A", "B"] and filas_enc == 1


def test_nombres_de_columnas_vacios_y_duplicados():
    celdas = [_celda_estructura(0, 0), _celda_estructura(0, 1),
              _celda_estructura(0, 2), _celda_estructura(0, 3)]
    encabezados, _ = nombres_de_columnas(celdas, ["VALOR", "", "VALOR", ""], 4)
    assert encabezados == ["VALOR", "col_2", "VALOR_2", "col_4"]


def test_nombres_de_columnas_colspan_reparte():
    celdas = [_celda_estructura(0, 0, colspan=2, encabezado=True),
              _celda_estructura(1, 0, encabezado=True),
              _celda_estructura(1, 1, encabezado=True)]
    encabezados, filas_enc = nombres_de_columnas(
        celdas, ["PERIODO", "INICIO", "FIN"], 2)
    assert encabezados == ["PERIODO INICIO", "PERIODO FIN"]
    assert filas_enc == 2


def test_construir_registros_con_span_no_duplica():
    celdas = [_celda_estructura(0, 0), _celda_estructura(0, 1),
              _celda_estructura(1, 0, colspan=2)]
    textos = ["A", "B", "total"]
    confianzas = [0.9, 0.9, 0.8]
    encabezados, filas_enc = nombres_de_columnas(celdas, textos, 2)
    registros = construir_registros(celdas, textos, confianzas, encabezados,
                                    filas_enc, 2)
    assert len(registros) == 1
    assert registros[0]["A"] == "total" and registros[0]["B"] == ""
    assert registros[0]["_celdas"]["A"]["colspan"] == 2
    assert registros[0]["_celdas"]["A"]["confianza"] == 0.8


def test_confianza_de_celda_min():
    assert confianza_de_celda(0.99, 0.42) == 0.42
    assert confianza_de_celda(0.7, None) == 0.7
    assert confianza_de_celda(0.5, 0.9) == 0.5


# -------------------------------- verificación --------------------------------

def _palabras_rejilla(filas, cols, paso_x=100, paso_y=40, ancho=30, alto=12):
    palabras = []
    for f in range(filas):
        for c in range(cols):
            x0, y0 = 10 + c * paso_x, 10 + f * paso_y
            palabras.append(PalabraEnTabla(f"c{f}{c}", (x0, y0, x0 + ancho,
                                                        y0 + alto), 0.9, f))
    return palabras


def test_contar_filas_y_columnas_rejilla_regular():
    palabras = _palabras_rejilla(4, 3)
    alto = 12.0
    assert contar_filas(palabras, alto) == 4
    assert contar_columnas(palabras, alto) == 3


def test_verificar_coincidencia_no_dudosa():
    palabras = _palabras_rejilla(4, 3)
    resultado = verificar(palabras, n_sueltas=0, filas_slanet=4, columnas_slanet=3)
    assert not resultado.dudosa
    assert resultado.filas_geometria == 4 and resultado.columnas_geometria == 3


def test_verificar_discrepancia_fuerte_marca_dudosa():
    palabras = _palabras_rejilla(4, 3)
    resultado = verificar(palabras, n_sueltas=0, filas_slanet=4, columnas_slanet=7)
    assert resultado.dudosa and "columnas" in resultado.motivo


def test_verificar_tolera_mas_menos_uno():
    palabras = _palabras_rejilla(4, 3)
    assert not verificar(palabras, 0, filas_slanet=5, columnas_slanet=3).dudosa


def test_verificar_sueltas_excesivas_marca_dudosa():
    palabras = _palabras_rejilla(2, 2)
    resultado = verificar(palabras, n_sueltas=4, filas_slanet=2, columnas_slanet=2)
    assert resultado.dudosa and "sin celda" in resultado.motivo


def test_verificar_rejilla_vacia_con_texto():
    palabras = _palabras_rejilla(2, 2)
    resultado = verificar(palabras, 0, filas_slanet=0, columnas_slanet=0)
    assert resultado.dudosa and "vacía" in resultado.motivo


# ------------------------------ serializaciones ------------------------------

def _tabla_minima():
    celdas = [
        Celda(0, 0, 1, 1, (0, 0, 10, 10), "COL|A", 0.9, 0.95, 0.9, True),
        Celda(0, 1, 1, 1, (10, 0, 20, 10), "B", 0.9, 0.95, 0.9, True),
        Celda(1, 0, 1, 1, (0, 10, 10, 20), "1", 0.8, 0.95, 0.8, False),
        Celda(1, 1, 1, 1, (10, 10, 20, 20), "<x>", 0.8, 0.95, 0.8, False),
    ]
    encabezados = ["COL|A", "B"]
    registros = [{"COL|A": "1", "B": "<x>", "_celdas": {}}]
    return Tabla(region=(0, 0, 20, 20), confianza_region=0.9, n_filas=2,
                 n_columnas=2, celdas=celdas, encabezados=encabezados,
                 registros=registros)


def test_markdown_escapa_pipes_y_html():
    # El ``|`` se escapa (rompería la tabla) y el HTML embebido se neutraliza
    # (``<x>`` → ``&lt;x&gt;``): el texto sale de documentos hostiles y el
    # Markdown lo abren otros. Defensa detallada en test_seguridad_salidas.py.
    md = _tabla_minima().markdown()
    lineas = md.splitlines()
    assert lineas[0] == "| COL\\|A | B |"
    assert lineas[2] == "| 1 | &lt;x&gt; |"


def test_csv_rfc4180():
    assert _tabla_minima().csv() == "COL|A,B\n1,<x>\n"


def test_html_escapa_y_estructura():
    html = _tabla_minima().html()
    assert html.startswith("<table><thead><tr><th>")
    assert "&lt;x&gt;" in html and "<tbody>" in html


def test_tabla_vacia_serializa_sin_crash():
    tabla = Tabla(region=(0, 0, 1, 1), confianza_region=0.5, n_filas=0,
                  n_columnas=0, celdas=[], encabezados=[], registros=[])
    assert tabla.markdown() == "" and tabla.csv() == "" \
        and tabla.html() == "<table></table>"


# ------------------------------- carga perezosa -------------------------------

def test_importar_legereocr_no_importa_tablas():
    """El paquete base jamás arrastra el módulo de tablas (ni sus modelos)."""
    codigo = ("import sys, legereocr; "
              "assert 'legereocr.tablas' not in sys.modules, 'tablas importado'")
    subprocess.run([sys.executable, "-c", codigo], check=True, cwd=RAIZ)


def test_importar_tablas_no_crea_sesiones_onnx():
    """Importar legereocr.tablas no debe cargar ningún ONNX (sesión perezosa)."""
    codigo = (
        "import sys, legereocr.tablas; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime cargado al importar'"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True, cwd=RAIZ)


# ----------------------------------- CLI -----------------------------------

def test_cli_tablas_formatos_mutuamente_excluyentes(capsys):
    from legereocr.cli import main

    with pytest.raises(SystemExit) as excinfo:   # argparse corta en el parseo
        main(["tablas", "x.png", "--md", "--csv"])
    assert excinfo.value.code == 2
    capsys.readouterr()


def test_cli_tablas_pagina_invalida_exit_2(tmp_path, capsys):
    from legereocr.cli import main

    ruta = tmp_path / "x.png"
    ruta.write_bytes(b"")
    assert main(["tablas", str(ruta), "--pagina", "0"]) == 2
    assert "--pagina" in capsys.readouterr().err


def test_cli_tablas_archivo_inexistente_exit_1(tmp_path, capsys):
    from legereocr.cli import main

    assert main(["tablas", str(tmp_path / "no_existe.png")]) == 1
    assert "error" in capsys.readouterr().err


# ------------------- integración con analizar() (sin modelos) -------------------

def _tabla_falsa() -> Tabla:
    return Tabla(region=(100.0, 200.0, 900.0, 600.0), confianza_region=0.91,
                 n_filas=2, n_columnas=2,
                 celdas=[], encabezados=["ITEM", "VALOR"],
                 registros=[{"ITEM": "1", "VALOR": "$800.000"}])


def _stub_procesar_pagina(pagina, imagen):
    """Stub de ``Legere._procesar_pagina`` que respeta su contrato de retorno."""
    def falso(self, cruda, devolver_imagen=False, hotwords=None,
              imagen_nativas=False):
        cruda.liberar_imagen()
        if devolver_imagen:
            return pagina, imagen
        return pagina
    return falso


def _png_minimo(tmp_path) -> Path:
    from PIL import Image

    ruta = tmp_path / "pagina.png"
    Image.new("RGB", (200, 100), "white").save(ruta)
    return ruta


def test_tablas_activas_interruptor(monkeypatch):
    from legereocr.api import _tablas_activas

    monkeypatch.delenv("LEGERE_TABLAS", raising=False)
    assert _tablas_activas(True) is True
    assert _tablas_activas(False) is False
    monkeypatch.setenv("LEGERE_TABLAS", "0")
    assert _tablas_activas(True) is False             # el entorno apaga
    monkeypatch.setenv("LEGERE_TABLAS", "1")
    assert _tablas_activas(False) is True             # y enciende
    monkeypatch.setenv("LEGERE_TABLAS", "  ")
    assert _tablas_activas(True) is True              # vacía: decide el parámetro


def test_analizar_tablas_adjunta_por_pagina_sin_tocar_json(tmp_path, monkeypatch):
    """``analizar(tablas=True)`` deja ``pagina.tablas`` (atributo dinámico):
    markdown/estructura lo consumen y el JSON canónico NO cambia."""
    from dataclasses import asdict

    import numpy as np

    import legereocr.tablas as mod_tablas
    from legereocr.api import Legere
    from legereocr.salidas.estructura import estructura
    from legereocr.salidas.markdown import markdown
    from legereocr.tipos import Pagina, Transformacion

    monkeypatch.delenv("LEGERE_TABLAS", raising=False)
    pagina = Pagina(indice=0, ancho=1000, alto=800,
                    lineas=[Linea("texto suelto", (100, 700, 300, 730), 0.99, [])],
                    transformacion=Transformacion())
    imagen = np.full((800, 1000, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(Legere, "_procesar_pagina",
                        _stub_procesar_pagina(pagina, imagen))
    capturado = {}

    def extraer_falso(objetivo, img, *, modelos_dir="modelos", perfil=None,
                      umbral_region=0.5):
        capturado["pagina"] = objetivo
        capturado["imagen"] = img
        return [_tabla_falsa()]

    monkeypatch.setattr(mod_tablas, "extraer_tablas", extraer_falso)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos")
    doc = ocr.analizar(_png_minimo(tmp_path), tablas=True)

    assert capturado["pagina"] is doc.paginas[0]
    assert capturado["imagen"] is imagen
    assert doc.paginas[0].tablas == [_tabla_falsa()]
    assert "tablas" not in asdict(doc.paginas[0])      # contrato congelado
    assert "| ITEM | VALOR |" in markdown(doc)         # tabla Markdown real
    assert estructura(doc)["paginas"][0]["tablas"][0]["registros"] == \
        [{"ITEM": "1", "VALOR": "$800.000"}]


def test_analizar_sin_tablas_no_adjunta_nada(tmp_path, monkeypatch):
    """Default ``tablas=False``: ni atributo ``tablas`` ni import del módulo."""
    from legereocr.api import Legere
    from legereocr.tipos import Pagina, Transformacion

    monkeypatch.delenv("LEGERE_TABLAS", raising=False)
    pagina = Pagina(indice=0, ancho=100, alto=100, lineas=[],
                    transformacion=Transformacion())
    monkeypatch.setattr(Legere, "_procesar_pagina",
                        _stub_procesar_pagina(pagina, None))
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos")
    doc = ocr.analizar(_png_minimo(tmp_path))
    assert not hasattr(doc.paginas[0], "tablas")


def test_analizar_tablas_error_de_pagina_no_tumba(tmp_path, monkeypatch):
    """Un fallo del extractor es DE PÁGINA (queda en ``tablas_error``); los
    ``ModelosFaltantesError`` sí se propagan (error de entorno)."""
    import numpy as np

    import legereocr.tablas as mod_tablas
    from legereocr.api import Legere, ModelosFaltantesError
    from legereocr.tipos import Pagina, Transformacion

    monkeypatch.delenv("LEGERE_TABLAS", raising=False)
    pagina = Pagina(indice=0, ancho=100, alto=100, lineas=[],
                    transformacion=Transformacion())
    imagen = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(Legere, "_procesar_pagina",
                        _stub_procesar_pagina(pagina, imagen))
    ruta = _png_minimo(tmp_path)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos")

    def revienta(*args, **kwargs):
        raise ValueError("rejilla imposible")

    monkeypatch.setattr(mod_tablas, "extraer_tablas", revienta)
    doc = ocr.analizar(ruta, tablas=True)
    assert doc.paginas[0].diagnostico["tablas_error"] == \
        "ValueError: rejilla imposible"
    assert not hasattr(doc.paginas[0], "tablas")

    def faltan_modelos(*args, **kwargs):
        raise ModelosFaltantesError("Faltan los modelos de tablas")

    monkeypatch.setattr(mod_tablas, "extraer_tablas", faltan_modelos)
    pagina.diagnostico.pop("tablas_error")
    with pytest.raises(ModelosFaltantesError):
        ocr.analizar(ruta, tablas=True)


def test_analizar_tablas_pdf_nativo_sin_modelos(tmp_path, monkeypatch):
    """``tablas=True`` en un PDF nativo SIN los modelos opcionales degrada en
    silencio (contrato clásico): no exige modelos ni adjunta nada. Con los
    modelos presentes las nativas SÍ extraen tablas (geometría nativa)."""
    import pikepdf

    from legereocr.api import Legere

    monkeypatch.delenv("LEGERE_TABLAS", raising=False)
    ruta = tmp_path / "nativo.pdf"
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pagina = pdf.pages[0]
        fuente = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        texto = ("Clausula primera: el contratista entregara los informes "
                 "pactados en el plazo convenido por las partes.")
        pagina.Contents = pdf.make_indirect(pikepdf.Stream(
            pdf, ("BT /F1 11 Tf 72 700 Td (" + texto + ") Tj ET").encode("cp1252")))
        pdf.save(ruta)
    doc = Legere(perfil="minimo",
                 modelos_dir=tmp_path / "sin_modelos").analizar(ruta, tablas=True)
    assert doc.paginas[0].origen_texto == "nativo"
    assert not hasattr(doc.paginas[0], "tablas")


def test_cli_markdown_estructura_aceptan_tablas(tmp_path, monkeypatch, capsys):
    """``--tablas`` del CLI llega como ``tablas=True`` a ``Legere.analizar``."""
    import legereocr.cli as cli
    from legereocr.tipos import Documento, Pagina, Transformacion

    llamadas = []

    class LegereFalso:
        def __init__(self, *args, **kwargs):
            pass

        def analizar(self, ruta, paginas=None, password=None, **kwargs):
            llamadas.append(kwargs)
            return Documento(paginas=[Pagina(
                indice=0, ancho=100, alto=100, lineas=[],
                transformacion=Transformacion())], ruta=str(ruta),
                version_pipeline="t")

    monkeypatch.setattr(cli, "Legere", LegereFalso)
    ruta = _png_minimo(tmp_path)
    assert cli.main(["markdown", str(ruta), "--tablas"]) == 0
    assert cli.main(["estructura", str(ruta), "--tablas"]) == 0
    capsys.readouterr()
    assert len(llamadas) == 2
    assert all(kw.get("tablas") is True for kw in llamadas)


# ------------------------------ e2e con modelos ------------------------------

def _pagina_sintetica_con_tabla(ruta):
    from PIL import Image, ImageDraw, ImageFont

    ancho, alto = 1654, 2339
    img = Image.new("RGB", (ancho, alto), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 34)
        negrita = ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", 40)
    except OSError:
        fuente = negrita = ImageFont.load_default(size=34)
    dibujo.text((550, 120), "CERTIFICADO DE PRUEBA", fill="black", font=negrita)
    x0, y0 = 160, 600
    anchos = [180, 700, 220, 320]
    cols = [x0]
    for a in anchos:
        cols.append(cols[-1] + a)
    filas = [y0 + i * 70 for i in range(4)]
    for x in cols:
        dibujo.line([(x, filas[0]), (x, filas[-1])], fill="black", width=3)
    for y in filas:
        dibujo.line([(cols[0], y), (cols[-1], y)], fill="black", width=3)
    contenido = [["ITEM", "DESCRIPCION", "CANTIDAD", "VALOR"],
                 ["1", "Servicios profesionales", "10", "$5.000.000"],
                 ["2", "Materiales de oficina", "2", "$800.000"]]
    for i, fila in enumerate(contenido):
        for j, texto in enumerate(fila):
            dibujo.text((cols[j] + 16, filas[i] + 16), texto,
                        fill="black", font=fuente)
    img.save(ruta)


@pytest.mark.slow
@requiere_modelos_tablas
def test_e2e_tabla_sintetica_a_registros(tmp_path):
    """Página sintética → pipeline real → extraer_tablas → registros correctos."""
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere

    ruta = tmp_path / "pagina_tabla.png"
    _pagina_sintetica_con_tabla(ruta)
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    cruda = next(iter(ingesta.iterar_paginas(ruta)))
    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
    assert imagen is not None

    tablas = mod_tablas.extraer_tablas(pagina, imagen, modelos_dir=MODELOS)
    assert len(tablas) == 1
    tabla = tablas[0]
    assert (tabla.n_filas, tabla.n_columnas) == (3, 4)
    assert tabla.encabezados == ["ITEM", "DESCRIPCION", "CANTIDAD", "VALOR"]
    assert not tabla.dudosa, tabla.motivo_dudosa
    assert tabla.registros[0]["ITEM"] == "1"
    assert tabla.registros[0]["VALOR"] == "$5.000.000"
    assert tabla.registros[1]["DESCRIPCION"] == "Materiales de oficina"
    # Confianza por celda: presente y acotada.
    celda_valor = tabla.registros[0]["_celdas"]["VALOR"]
    assert 0.0 < celda_valor["confianza"] <= 1.0
    # Serializaciones pobladas.
    assert "$800.000" in tabla.csv() and "| ITEM |" in tabla.markdown()
    assert tabla.html().count("<tr>") == 3
    # Consenso (ago 2026): la tabla con bordes la ven AMBOS motores y gana la
    # versión anclada a las líneas reales; su verificación lleva el veredicto
    # del consenso en vez del re-conteo geométrico del camino SLANet.
    assert tabla.verificacion["consenso"] == "ambos"
    assert tabla.verificacion["motor"] == "lineas"
    assert tabla.verificacion["celdas_fisicas"] == 12
    # Con el consenso APAGADO vuelve el camino SLANet clásico y su verificación.
    import os
    os.environ["LEGERE_TABLAS_CONSENSO"] = "0"
    try:
        clasicas = mod_tablas.extraer_tablas(pagina, imagen, modelos_dir=MODELOS)
    finally:
        os.environ.pop("LEGERE_TABLAS_CONSENSO", None)
    assert len(clasicas) == 1
    assert clasicas[0].verificacion["filas_geometria"] == 3
    assert clasicas[0].verificacion["columnas_geometria"] == 4
    assert clasicas[0].registros[0]["VALOR"] == "$5.000.000"


@pytest.mark.slow
@requiere_modelos_tablas
def test_e2e_pagina_sin_tabla_lista_vacia(tmp_path):
    """Una página de solo texto no inventa tablas."""
    from PIL import Image, ImageDraw, ImageFont

    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere

    img = Image.new("RGB", (1654, 2339), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 36)
    except OSError:
        fuente = ImageFont.load_default(size=36)
    for i in range(8):
        dibujo.text((160, 300 + i * 60),
                    "Texto corrido de un parrafo cualquiera sin estructura.",
                    fill="black", font=fuente)
    ruta = tmp_path / "solo_texto.png"
    img.save(ruta)

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    cruda = next(iter(ingesta.iterar_paginas(ruta)))
    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
    assert mod_tablas.extraer_tablas(pagina, imagen, modelos_dir=MODELOS) == []


@pytest.mark.slow
@requiere_modelos_tablas
def test_e2e_analizar_tablas_hasta_markdown(tmp_path):
    """Camino público completo: ``analizar(tablas=True)`` → ``markdown``/
    ``estructura`` con la tabla REAL como registros (la integración del nivel 3)."""
    from legereocr.api import Legere
    from legereocr.salidas.estructura import estructura
    from legereocr.salidas.markdown import markdown

    ruta = tmp_path / "pagina_tabla.png"
    _pagina_sintetica_con_tabla(ruta)
    doc = Legere(perfil="minimo", modelos_dir=MODELOS).analizar(ruta, tablas=True)

    tablas = getattr(doc.paginas[0], "tablas", [])
    assert len(tablas) == 1 and tablas[0].encabezados == \
        ["ITEM", "DESCRIPCION", "CANTIDAD", "VALOR"]
    md = markdown(doc)
    assert "| ITEM | DESCRIPCION | CANTIDAD | VALOR |" in md
    assert "| 2 | Materiales de oficina | 2 | $800.000 |" in md
    assert "```text" not in md          # la tabla real sustituyó al monoespaciado
    est = estructura(doc)
    assert est["paginas"][0]["tablas"][0]["n_columnas"] == 4


def test_linea_con_espacio_normal_no_se_parte_entre_celdas():
    cajas = [(0, 0, 100, 20), (100, 0, 200, 20), (200, 0, 300, 20)]
    # «TOTAL A PAGAR»: espacios normales (4 px sobre 14 px de alto) cruzando el borde x=100.
    frase = [PalabraEnTabla("TOTAL", (30, 3, 82, 17), 0.99, 0),
             PalabraEnTabla("A", (86, 3, 98, 17), 0.99, 0),
             PalabraEnTabla("PAGAR", (102, 3, 160, 17), 0.99, 0)]
    # «40 $ 21.500»: hueco de columna (40 px): sigue partiéndose.
    pegada = [PalabraEnTabla("40", (60, 23, 80, 37), 0.99, 1),
              PalabraEnTabla("$", (130, 23, 140, 37), 0.99, 1)]
    cajas2 = cajas + [(0, 20, 100, 40), (100, 20, 200, 40)]
    por_celda, _ = asignar_a_celdas(frase + pegada, cajas2)
    celdas_frase = [c for c in por_celda[:3] if c]
    assert len(celdas_frase) == 1 and [p.texto for p in celdas_frase[0]] == ["TOTAL", "A", "PAGAR"]
    assert [p.texto for p in por_celda[3]] == ["40"]
    assert [p.texto for p in por_celda[4]] == ["$"]
