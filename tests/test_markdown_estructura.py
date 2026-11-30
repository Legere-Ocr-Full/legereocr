"""Tests de las salidas semánticas: ``markdown`` y ``estructura`` + CLI.

Sin modelos: páginas sintéticas construidas a mano (la capa relacional es
geometría pura) y PDFs nativos por el CLI. El punto de integración con el
módulo de tablas (nivel 3) se ejercita con duck typing (dicts).
"""

from __future__ import annotations

import json
from pathlib import Path

import pikepdf
import pytest

from legereocr.cli import main
from legereocr.salidas import estructura, markdown
from legereocr.salidas.estructura import estructura_pagina
from legereocr.salidas.markdown import markdown_pagina
from legereocr.tipos import Documento, Linea, Pagina, Transformacion


def L(texto: str, x0: float, y0: float, x1: float, y1: float,
      conf: float = 0.98) -> Linea:
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)),
                 confianza=conf, palabras=[])


def _pagina_tipo(indice: int = 0) -> Pagina:
    """Página sintética con título, formulario, lista y párrafo des-guionable."""
    lineas = [
        L("INFORME GENERAL", 300, 40, 700, 92),
        L("Codigo:", 100, 200, 220, 230),
        L("XY-77", 400, 202, 520, 232),
        L("Serie:", 100, 250, 210, 280),
        L("202600000926", 400, 252, 640, 282),
        L("• primer punto del listado de cosas", 100, 350, 560, 378),
        L("• segundo punto del listado", 100, 390, 500, 418),
        L("este parrafo trae una palabra par-", 100, 500, 700, 530),
        L("tida y otra linea de texto corrido", 100, 540, 690, 570),
    ]
    return Pagina(indice=indice, ancho=1000, alto=1200, lineas=lineas,
                  transformacion=Transformacion())


def _doc(*paginas: Pagina) -> Documento:
    return Documento(paginas=list(paginas), ruta="doc.pdf",
                     version_pipeline="test")


# --------------------------------- markdown ---------------------------------

def test_markdown_render_completo():
    md = markdown(_doc(_pagina_tipo()))
    assert md.startswith("<!-- página 1 -->")
    assert "# INFORME GENERAL" in md
    assert "**Codigo:** XY-77" in md
    assert "**Serie:** 202600000926" in md
    assert "- primer punto del listado de cosas" in md
    assert "- segundo punto del listado" in md
    assert "partida" in md                       # des-guionado del párrafo
    assert "par-\n" not in md


def test_markdown_paginas_separadas_y_vacias():
    vacia = Pagina(indice=1, ancho=100, alto=100, lineas=[],
                   transformacion=Transformacion())
    md = markdown(_doc(_pagina_tipo(0), vacia))
    assert "<!-- página 1 -->" in md and "<!-- página 2 -->" in md
    assert md.rstrip().endswith("<!-- página 2 -->")   # vacía: solo el marcador


def test_markdown_pagina_nativa_pasa_tal_cual():
    nativa = Pagina(indice=0, ancho=612, alto=792,
                    lineas=[L("texto de la capa nativa", 0, 0, 0, 0, conf=1.0)],
                    transformacion=Transformacion(), origen_texto="nativo")
    assert markdown_pagina(nativa) == "texto de la capa nativa"


def test_markdown_dudosas_excluidas():
    pagina = _pagina_tipo()
    pagina.lineas.append(L("garabato", 100, 700, 300, 730, conf=0.2))
    pagina.diagnostico = {"n_dudosas": 1}
    assert "garabato" not in markdown_pagina(pagina)


def test_markdown_bloque_tabla_cae_a_monoespaciado():
    """Sin el módulo de tablas, el bloque tipo tabla va en bloque de código."""
    lineas = []
    for fila in range(4):
        y = 100 + fila * 45
        for col in range(4):
            x = 100 + col * 200
            lineas.append(L(f"c{fila}{col}", x, y, x + 90, y + 26))
    pagina = Pagina(indice=0, ancho=1000, alto=600, lineas=lineas,
                    transformacion=Transformacion())
    md = markdown_pagina(pagina)
    assert md.startswith("```text")
    assert md.rstrip().endswith("```")
    assert "c00" in md and "c33" in md


def test_markdown_tabla_nivel3_sustituye_al_bloque():
    """Con Pagina.tablas (módulo de tablas): tabla Markdown en lugar del bloque."""
    pagina = _pagina_tipo()
    pagina.tablas = [{
        "caja": (90.0, 340.0, 580.0, 425.0),     # cubre el bloque de lista
        "encabezados": ["ITEM", "VALOR"],
        "registros": [{"ITEM": "1", "VALOR": "$100"},
                      {"ITEM": "2", "VALOR": "$2|00"}],
    }]
    md = markdown_pagina(pagina)
    assert "| ITEM | VALOR |" in md
    assert "| --- | --- |" in md
    assert "| 2 | $2\\|00 |" in md               # el pipe de celda se escapa
    assert "primer punto" not in md              # el bloque cubierto se sustituye
    assert "**Codigo:** XY-77" in md             # el resto de la página sigue


def test_markdown_tabla_nivel3_encabezado_con_pipe_conserva_valores():
    """Regresión: un encabezado de tabla dict con '|' (o salto de línea) NO
    debe perder los valores de su columna. El bug previo escapaba el encabezado
    ('A|B' → 'A\\|B') y luego buscaba en el registro con esa clave escapada, que
    no existe (el registro viene keyado por el encabezado CRUDO) → celda vacía;
    con encabezados que colisionan tras escapar, incluso cruzaba valores."""
    pagina = _pagina_tipo()
    pagina.tablas = [{
        "caja": (90.0, 340.0, 580.0, 425.0),     # cubre el bloque de lista
        "encabezados": ["A|B", "C\nD"],
        "registros": [{"A|B": "1", "C\nD": "2"}],
    }]
    md = markdown_pagina(pagina)
    assert "| A\\|B | C D |" in md                # encabezado escapado al MOSTRAR
    assert "| 1 | 2 |" in md                      # ...pero los valores se conservan
    # colisión tras escapar: 'A|B' y 'A\\|B' no deben cruzar sus valores
    pagina.tablas = [{
        "caja": (90.0, 340.0, 580.0, 425.0),
        "encabezados": ["A|B", "A\\|B"],
        "registros": [{"A|B": "uno", "A\\|B": "dos"}],
    }]
    assert "| uno | dos |" in markdown_pagina(pagina)


def test_markdown_formulario_dos_columnas_no_duplica_campos():
    """Regresión (medido en la prueba de tarea, doc_08 orden de compra): un
    formulario a dos columnas con un título centrado se parte en DOS bloques
    campo_formulario, pero la envolvente del bloque izquierdo se ensancha por
    el título hasta cubrir la columna derecha. Antes, los 3 campos de la derecha
    caían geométricamente en AMBOS bloques y se emitían DOS veces (ni como par
    ni como texto plano deben repetirse). Cajas tomadas de la corrida sobre el banco sintético de tarea."""
    lineas = [
        L("ORDEN DE COMPRA", 587, 142, 1115, 196),       # título centrado: ensancha
        L("OC-2025-6567", 722, 217, 982, 265),
        # columna izquierda (inline "Etiqueta: valor")
        L("Numero de orden: OC-2025-6567", 123, 327, 670, 371),
        L("CDP No.: 2025012496", 122, 388, 494, 437),
        L("Proveedor: Pedro Antonio Rojas Cantor", 122, 452, 757, 502),
        L("Ciudad de entrega: Ibague", 123, 515, 568, 568),
        # columna derecha (otro bloque por el salto de columna del orden)
        L("Fecha de la orden: 08/05/2025", 865, 327, 1363, 371),
        L("Fecha del CDP: 2026-04-01", 865, 391, 1313, 436),
        L("NIT: 949.989.881-1", 863, 454, 1179, 498),
    ]
    pagina = Pagina(indice=0, ancho=1654, alto=1240, lineas=lineas,
                    transformacion=Transformacion())
    md = markdown_pagina(pagina)
    # cada campo aparece EXACTAMENTE una vez (ni como **par** ni como texto plano)
    for etiqueta in ("Fecha de la orden", "Fecha del CDP", "NIT",
                     "Numero de orden", "CDP No", "Proveedor", "Ciudad de entrega"):
        assert md.count(etiqueta) == 1, (etiqueta, md)
    # y los valores de la derecha tampoco se repiten en texto
    for valor in ("08/05/2025", "2026-04-01", "949.989.881-1"):
        assert md.count(valor) == 1, (valor, md)


def test_markdown_tabla_nivel3_sin_caja_va_al_final():
    pagina = _pagina_tipo()
    pagina.tablas = [{"encabezados": ["A"], "registros": [{"A": "1"}]}]
    md = markdown_pagina(pagina)
    assert md.rstrip().endswith("| 1 |")


def test_markdown_tabla_nivel3_sustitucion_por_linea_sin_duplicar():
    """Bloque que fundió formulario + tabla (medido en la prueba de tarea):
    la tabla calla SOLO sus líneas — los campos del formulario siguen, el
    contenido de la tabla no se duplica y la tabla queda en su posición."""
    lineas = [
        L("Codigo:", 100, 100, 220, 130), L("XY-77", 400, 102, 520, 132),
        # las "filas" de la tabla, pegadas al formulario (mismo bloque)
        L("ITEM", 100, 160, 180, 190), L("VALOR", 400, 160, 520, 190),
        L("1", 100, 200, 130, 230), L("$100", 400, 200, 500, 230),
        # y un cierre de texto libre debajo de la tabla
        L("Observaciones: ninguna", 100, 260, 480, 290),
    ]
    pagina = Pagina(indice=0, ancho=1000, alto=400, lineas=lineas,
                    transformacion=Transformacion())
    pagina.tablas = [{
        "caja": (90.0, 150.0, 560.0, 240.0),     # cubre SOLO las 4 líneas de tabla
        "encabezados": ["ITEM", "VALOR"],
        "registros": [{"ITEM": "1", "VALOR": "$100"}],
    }]
    md = markdown_pagina(pagina)
    assert "**Codigo:** XY-77" in md             # el formulario sobrevive
    assert "| ITEM | VALOR |" in md
    assert md.count("$100") == 1                 # sin duplicación
    assert "ITEM\nVALOR" not in md               # las líneas crudas se callaron
    assert "Observaciones" in md and "ninguna" in md   # el cierre sobrevive
    # orden del flujo: campo → tabla → texto de cierre
    assert (md.index("**Codigo:**") < md.index("| ITEM |")
            < md.index("Observaciones"))


def test_markdown_tabla_nivel3_dudosa_no_suprime():
    """Una tabla dudosa (verificación geométrica discrepante) no calla texto:
    va al final y el texto original queda íntegro."""
    pagina = _pagina_tipo()
    pagina.tablas = [{
        "caja": (90.0, 340.0, 580.0, 425.0),     # cubriría el bloque de lista
        "dudosa": True,
        "encabezados": ["ITEM", "VALOR"],
        "registros": [{"ITEM": "1", "VALOR": "$100"}],
    }]
    md = markdown_pagina(pagina)
    assert "primer punto" in md                  # nada se suprime
    assert md.rstrip().endswith("| 1 | $100 |")  # la tabla igual se reporta


def test_markdown_tabla_nivel3_sin_estructura_se_ignora():
    pagina = _pagina_tipo()
    pagina.tablas = [{"caja": (0, 0, 10, 10)}]   # sin encabezados/registros
    assert "primer punto" in markdown_pagina(pagina)


def test_markdown_tabla_nivel3_objeto_con_markdown_y_region():
    """La ``Tabla`` real del módulo de tablas: ``region`` (no ``caja``) y su
    propio ``markdown()`` — el duck typing debe preferir ambos."""

    class TablaParecida:
        region = (90.0, 340.0, 580.0, 425.0)     # cubre el bloque de lista
        encabezados = ["A"]
        registros = [{"A": "ignorado"}]

        def markdown(self):
            return "| PROPIO |\n| --- |\n| x |"

    pagina = _pagina_tipo()
    pagina.tablas = [TablaParecida()]
    md = markdown_pagina(pagina)
    assert "| PROPIO |" in md                    # usa el markdown() del dueño
    assert "ignorado" not in md
    assert "primer punto" not in md              # y la región sí sustituye


# -------------------------------- estructura --------------------------------

def test_estructura_documento_serializable():
    est = estructura(_doc(_pagina_tipo()))
    assert est["ruta"] == "doc.pdf" and est["n_paginas"] == 1
    pagina = est["paginas"][0]
    assert pagina["indice"] == 0
    assert {"tipo", "caja", "texto", "n_lineas", "confianza"} <= set(
        pagina["bloques"][0].keys())
    tipos = [b["tipo"] for b in pagina["bloques"]]
    assert tipos == ["titulo", "campo_formulario", "lista", "parrafo"]
    # formato del diseño (docs/DISENO.md) para campos
    campo = pagina["campos"][0]
    assert set(campo.keys()) == {"etiqueta", "valor", "caja_etiqueta",
                                 "caja_valor", "confianza"}
    assert campo["etiqueta"] == "Codigo" and campo["valor"] == "XY-77"
    assert "tablas" not in pagina                # la clave solo aparece si hay
    json.dumps(est, ensure_ascii=False)          # serializable de verdad


def test_estructura_incluye_tablas_si_hay():
    pagina = _pagina_tipo()
    pagina.tablas = [{"encabezados": ["A"], "registros": [{"A": "1"}]}]
    est = estructura_pagina(pagina)
    assert est["tablas"] == [{"encabezados": ["A"], "registros": [{"A": "1"}]}]
    json.dumps(est, ensure_ascii=False)


def test_estructura_pagina_nativa_sin_bloques():
    nativa = Pagina(indice=0, ancho=612, alto=792,
                    lineas=[L("texto nativo", 0, 0, 0, 0, conf=1.0)],
                    transformacion=Transformacion(), origen_texto="nativo")
    est = estructura_pagina(nativa)
    assert est["origen_texto"] == "nativo"
    assert est["bloques"] == [] and est["campos"] == []


# ----------------------------------- CLI -----------------------------------

TEXTO_NATIVO = ("Clausula primera: el contratista entregara los informes "
                "segun lo pactado en el presente contrato sin demora.")


def _pdf_nativo(ruta: Path, textos: list[str]) -> Path:
    with pikepdf.new() as doc:
        for texto in textos:
            doc.add_blank_page(page_size=(612, 792))
            pagina = doc.pages[-1]
            fuente = doc.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
                Encoding=pikepdf.Name.WinAnsiEncoding))
            pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
            pagina.Contents = doc.make_indirect(pikepdf.Stream(
                doc, ("BT /F1 11 Tf 72 700 Td (" + texto + ") Tj ET")
                .encode("cp1252")))
        doc.save(ruta)
    return ruta


def _args(tmp_path: Path) -> list[str]:
    return ["--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")]


def test_cli_markdown_pdf_nativo(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "nativo.pdf", [TEXTO_NATIVO])
    assert main(["markdown", str(ruta)] + _args(tmp_path)) == 0
    salida = capsys.readouterr().out
    assert "<!-- página 1 -->" in salida
    assert "Clausula primera" in salida


def test_cli_estructura_stdout_y_archivo(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "nativo.pdf", [TEXTO_NATIVO])
    assert main(["estructura", str(ruta)] + _args(tmp_path)) == 0
    est = json.loads(capsys.readouterr().out)
    assert est["n_paginas"] == 1
    assert est["paginas"][0]["origen_texto"] == "nativo"

    destino = tmp_path / "salida.json"
    assert main(["estructura", str(ruta), "--json", str(destino)]
                + _args(tmp_path)) == 0
    encima = capsys.readouterr()
    assert "estructura escrita" in encima.err
    assert json.loads(destino.read_text(encoding="utf-8"))["n_paginas"] == 1


def test_cli_estructura_no_pisa_la_entrada(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "nativo.pdf", [TEXTO_NATIVO])
    codigo = main(["estructura", str(ruta), "--json", str(ruta)] + _args(tmp_path))
    assert codigo == 2
    assert "jamás se sobrescribe" in capsys.readouterr().err


def test_cli_ayuda_lista_los_subcomandos(capsys):
    assert main([]) == 0
    salida = capsys.readouterr().out
    assert "markdown" in salida and "estructura" in salida
