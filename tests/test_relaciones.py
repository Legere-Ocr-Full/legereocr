"""Tests de la capa relacional: bloques, campos e integración.

Tres niveles:

* unitarios sin modelos: ``agrupar`` (geometría pura, tipado), ``Bloque.texto()``
  (des-guionado), ``detectar_campos`` (las cuatro señales y sus rechazos) y
  ``extraer`` (política de dudosas, idempotencia);
* integración sin modelos: ``Legere.analizar`` con un PDF nativo (atributos
  presentes, interruptor ``LEGERE_RELACIONES``);
* e2e con modelos (``slow``): imagen sintética de formulario → los campos
  salen como ``Campo``; y el PDF real del humo (vía la evidencia
  gitignorada del humo) → sus parejas etiqueta/valor salen como ``Campos``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from legereocr.api import _relaciones_activas
from legereocr.relaciones import agrupar, de_pagina, detectar_campos, extraer
from legereocr.tipos import Bloque, Campo, Documento, Linea, Pagina, Palabra, Transformacion

RAIZ = Path(__file__).resolve().parent.parent
from tests._modelos import dir_modelos  # noqa: E402
MODELOS = dir_modelos()
_ARCHIVOS_MODELOS = (
    "ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
    "rec_latin_charset.txt", "PP-LCNet_x1_0_doc_ori.onnx",
    "ch_PP-LCNet_x0_25_textline_ori.onnx",
)
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / nombre).exists() for nombre in _ARCHIVOS_MODELOS),
    reason="modelos/ no descargados")


def L(texto: str, x0: float, y0: float, x1: float, y1: float,
      conf: float = 0.98, palabras: list | None = None) -> Linea:
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)),
                 confianza=conf, palabras=palabras or [])


def _pagina(lineas: list[Linea], ancho: int = 1000, alto: int = 1400,
            **kwargs) -> Pagina:
    return Pagina(indice=0, ancho=ancho, alto=alto, lineas=lineas,
                  transformacion=Transformacion(), **kwargs)


# ------------------------------- agrupar (nivel 1) -------------------------------

def test_parrafo_no_se_parte():
    """Líneas contiguas de altura similar y misma columna = UN bloque parrafo."""
    lineas = [L(f"linea {i} de un parrafo de texto corrido normal",
                100, 100 + i * 40, 880 - (i % 3) * 60, 130 + i * 40)
              for i in range(6)]
    bloques = agrupar(lineas, 1000, 1400)
    assert len(bloques) == 1
    assert bloques[0].tipo == "parrafo"
    assert len(bloques[0].lineas) == 6


def test_titulo_alto_y_corto_abre_bloque_propio():
    lineas = [
        L("ENCABEZADO PRINCIPAL", 250, 50, 750, 110),       # 60 px de alto
        L("cuerpo de texto que sigue al encabezado en la pagina", 100, 130, 900, 160),
        L("y otra linea del mismo cuerpo de texto corrido aqui", 100, 200, 880, 230),
    ]
    bloques = agrupar(lineas, 1000, 1400)
    assert [b.tipo for b in bloques] == ["titulo", "parrafo"]
    assert bloques[0].lineas[0].texto == "ENCABEZADO PRINCIPAL"


def test_hueco_vertical_grande_abre_bloque():
    lineas = [
        L("primer parrafo en su sitio de siempre", 100, 100, 700, 130),
        L("segunda linea del primer parrafo aqui", 100, 140, 690, 170),
        L("otro parrafo tras un hueco grande de verdad", 100, 400, 720, 430),
    ]
    bloques = agrupar(lineas, 1000, 1400)
    assert len(bloques) == 2
    assert [len(b.lineas) for b in bloques] == [2, 1]


def test_columnas_en_orden_de_lectura_no_se_funden():
    """Orden de lectura col 1 → col 2: el salto hacia ARRIBA abre bloque."""
    col1 = [L(f"columna uno renglon {i}", 80, 100 + i * 40, 450, 130 + i * 40,
              palabras=[])
            for i in range(4)]
    col2 = [L(f"columna dos renglon {i}", 550, 100 + i * 40, 920, 130 + i * 40)
            for i in range(4)]
    for i, linea in enumerate(col1 + col2):       # orden de lectura ya resuelto
        linea.orden = i
    bloques = agrupar(col1 + col2, 1000, 1400)
    assert len(bloques) == 2
    assert all(b.tipo == "parrafo" for b in bloques)
    assert [len(b.lineas) for b in bloques] == [4, 4]


def test_lista_por_vinetas_y_numeracion():
    con_vinetas = [L(f"• item numero {i} del listado", 100, 100 + i * 40,
                     500, 128 + i * 40) for i in range(3)]
    numerada = [L(f"{i + 1}. punto numero {i} del documento", 100, 100 + i * 40,
                  520, 128 + i * 40) for i in range(3)]
    assert agrupar(con_vinetas, 1000, 1400)[0].tipo == "lista"
    assert agrupar(numerada, 1000, 1400)[0].tipo == "lista"


def test_formulario_en_rejilla_tipado():
    lineas = []
    for i, (etiqueta, valor) in enumerate(
            [("Referencia:", "AZ-9912"), ("Cantidad:", "42"),
             ("Serie:", "202600000926")]):
        y = 100 + i * 50
        lineas.append(L(etiqueta, 100, y, 240, y + 28))
        lineas.append(L(valor, 400, y + 2, 600, y + 30))
    bloques = agrupar(lineas, 1000, 1400)
    assert len(bloques) == 1
    assert bloques[0].tipo == "campo_formulario"


def test_tabla_densa_tipada_sin_estructura():
    """Rejilla de 3+ segmentos por fila → tipo "tabla" (la estructura es del nivel 3)."""
    lineas = []
    for fila in range(4):
        y = 100 + fila * 45
        for col in range(4):
            x = 100 + col * 200
            lineas.append(L(f"c{fila}{col}", x, y, x + 90, y + 26))
    bloques = agrupar(lineas, 1000, 1400)
    assert len(bloques) == 1
    assert bloques[0].tipo == "tabla"


def test_lineas_sin_caja_o_sin_texto_no_forman_bloques():
    lineas = [L("", 100, 100, 500, 130),
              L("texto nativo", 0, 0, 0, 0),
              L("   ", 100, 200, 300, 230)]
    assert agrupar(lineas, 1000, 1400) == []
    assert agrupar([], 1000, 1400) == []


def test_bloque_texto_desguiona_parrafos():
    lineas = [
        L("este parrafo trae una palabra par-", 100, 100, 700, 130),
        L("tida al final del renglon y sigue", 100, 140, 680, 170),
    ]
    bloque = agrupar(lineas, 1000, 1400)[0]
    assert bloque.tipo == "parrafo"
    assert "partida" in bloque.texto()
    assert "par- tida" not in bloque.texto()


def test_bloque_texto_une_filas_visuales_en_formulario():
    lineas = [L("Codigo:", 100, 100, 220, 128), L("XY-77", 400, 102, 520, 130),
              L("Serie:", 100, 150, 200, 178), L("99-A", 400, 152, 500, 180)]
    bloque = agrupar(lineas, 1000, 1400)[0]
    assert bloque.texto() == "Codigo: XY-77\nSerie: 99-A"
    # la caja del bloque es la envolvente de sus líneas
    assert bloque.caja == (100.0, 100.0, 520.0, 180.0)


# ---------------------------- detectar_campos (nivel 2) ----------------------------

def test_campo_mismo_renglon_con_dos_puntos():
    lineas = [L("Referencia:", 100, 100, 240, 128, conf=0.95),
              L("AZ-9912", 420, 102, 560, 130, conf=0.91),
              L("Cantidad:", 100, 150, 230, 178),
              L("42 unidades", 420, 152, 600, 180)]
    campos = detectar_campos(lineas)
    assert [(c.etiqueta, c.valor) for c in campos] == [
        ("Referencia", "AZ-9912"), ("Cantidad", "42 unidades")]
    # confianza: mínima de las líneas implicadas (señal fuerte, sin castigo)
    assert campos[0].confianza == pytest.approx(0.91)
    assert campos[0].caja_etiqueta == (100.0, 100.0, 240.0, 128.0)
    assert campos[0].caja_valor == (420.0, 102.0, 560.0, 130.0)


def test_campo_valor_debajo_alineado():
    lineas = [L("Registro:", 100, 100, 230, 128),
              L("77-KQ-21", 104, 140, 260, 168)]
    campos = detectar_campos(lineas)
    assert [(c.etiqueta, c.valor) for c in campos] == [("Registro", "77-KQ-21")]
    # señal débil (solo geometría): confianza castigada por SENAL_DEBIL
    assert campos[0].confianza == pytest.approx(0.98 * 0.9)


def test_campo_valor_debajo_desalineado_no_se_inventa():
    """Un segmento debajo pero corrido en X no es el valor de la etiqueta."""
    lineas = [L("Registro:", 100, 100, 230, 128),
              L("texto lejano", 600, 140, 800, 168)]
    campos = detectar_campos(lineas)
    assert campos == []


def test_campo_inline_parte_caja_por_palabras():
    palabras = [Palabra("Total:", (100.0, 100.0, 190.0, 128.0), 0.99),
                Palabra("1.234.567", (210.0, 100.0, 380.0, 128.0), 0.97)]
    lineas = [L("Total: 1.234.567", 100, 100, 380, 128, conf=0.97,
                palabras=palabras)]
    campos = detectar_campos(lineas)
    assert [(c.etiqueta, c.valor) for c in campos] == [("Total", "1.234.567")]
    assert campos[0].caja_etiqueta == (100.0, 100.0, 190.0, 128.0)
    assert campos[0].caja_valor == (210.0, 100.0, 380.0, 128.0)


def test_campo_inline_sin_palabras_parte_proporcional():
    lineas = [L("Total: 99", 100, 100, 280, 128)]
    campos = detectar_campos(lineas)
    assert len(campos) == 1
    x_corte = campos[0].caja_etiqueta[2]
    assert campos[0].caja_valor[0] == x_corte
    assert 100.0 < x_corte < 280.0


def test_rejilla_sin_dos_puntos_detecta_pares():
    """Columna izquierda consistente en bloque formulario: etiquetas sin ':'."""
    lineas = []
    for i, (etiqueta, valor) in enumerate(
            [("Serie", "AA-11"), ("Lote", "BB-22"), ("Turno", "CC-33")]):
        y = 100 + i * 50
        lineas.append(L(etiqueta, 100, y, 220, y + 28))
        lineas.append(L(valor, 400, y + 2, 520, y + 30))
    bloques = agrupar(lineas, 1000, 1400)
    assert bloques[0].tipo == "campo_formulario"
    campos = detectar_campos(bloques)
    assert [(c.etiqueta, c.valor) for c in campos] == [
        ("Serie", "AA-11"), ("Lote", "BB-22"), ("Turno", "CC-33")]
    assert all(c.confianza == pytest.approx(0.98 * 0.9) for c in campos)


def test_parrafo_largo_con_dos_puntos_no_fabrica_campos():
    """Precisión primero: el texto corrido con ':' no es un formulario."""
    lineas = [
        L("el acuerdo contempla lo siguiente: una serie de", 100, 100, 800, 130),
        L("obligaciones que las partes aceptan sin reserva", 100, 140, 790, 170),
        L("alguna y que constan en el anexo: el detalle va", 100, 180, 780, 210),
        L("en las paginas siguientes del presente documento", 100, 220, 800, 250),
    ]
    bloques = agrupar(lineas, 1000, 1400)
    assert bloques[0].tipo == "parrafo"
    assert detectar_campos(bloques) == []


def test_lista_y_tabla_no_fabrican_campos():
    lista = Bloque(tipo="lista", caja=(0, 0, 10, 10),
                   lineas=[L("1. algo: cosa", 0, 0, 10, 10)])
    tabla = Bloque(tipo="tabla", caja=(0, 0, 10, 10),
                   lineas=[L("celda: x", 0, 0, 10, 10)])
    assert detectar_campos([lista, tabla]) == []


def test_varios_pares_en_la_misma_fila():
    lineas = [L("Folio:", 100, 100, 180, 128), L("123", 200, 102, 260, 130),
              L("Año:", 400, 100, 460, 128), L("2026", 480, 102, 560, 130),
              L("Sede:", 100, 150, 175, 178), L("Norte", 200, 152, 280, 180)]
    campos = detectar_campos(lineas)
    assert [(c.etiqueta, c.valor) for c in campos] == [
        ("Folio", "123"), ("Año", "2026"), ("Sede", "Norte")]


def test_detectar_campos_entrada_invalida():
    with pytest.raises(TypeError):
        detectar_campos([L("a", 0, 0, 1, 1), "no es linea"])


# ------------------------------- extraer / api -------------------------------

def test_extraer_rellena_bloques_y_campos():
    lineas = [L("Codigo:", 100, 100, 220, 128), L("XY-77", 400, 102, 520, 130)]
    doc = Documento(paginas=[_pagina(lineas)], ruta="x.pdf", version_pipeline="t")
    assert extraer(doc) is doc
    pagina = doc.paginas[0]
    assert pagina.bloques and pagina.bloques[0].tipo == "campo_formulario"
    assert [(c.etiqueta, c.valor) for c in pagina.campos] == [("Codigo", "XY-77")]
    # idempotente
    extraer(doc)
    assert len(pagina.bloques) == 1 and len(pagina.campos) == 1


def test_extraer_excluye_dudosas():
    """Las dudosas (últimas n_dudosas líneas) no fabrican bloques ni campos."""
    lineas = [L("Codigo:", 100, 100, 220, 128), L("XY-77", 400, 102, 520, 130),
              L("Ruido:", 100, 300, 220, 328, conf=0.3),
              L("$$", 400, 302, 520, 330, conf=0.2)]
    pagina = _pagina(lineas, diagnostico={"n_dudosas": 2})
    extraer(Documento(paginas=[pagina], ruta="x.pdf", version_pipeline="t"))
    assert len(pagina.campos) == 1
    assert pagina.campos[0].etiqueta == "Codigo"
    assert all("Ruido" not in b.texto() for b in pagina.bloques)


def test_de_pagina_no_muta():
    lineas = [L("Codigo:", 100, 100, 220, 128), L("XY-77", 400, 102, 520, 130)]
    pagina = _pagina(lineas)
    bloques, campos = de_pagina(pagina)
    assert bloques and campos
    assert pagina.bloques == [] and pagina.campos == []   # sin efectos secundarios
    # con la página ya extraída devuelve lo almacenado (mismos objetos)
    pagina.bloques, pagina.campos = bloques, campos
    assert de_pagina(pagina) == (bloques, campos)


def test_relaciones_activas_interruptor(monkeypatch):
    monkeypatch.delenv("LEGERE_RELACIONES", raising=False)
    assert _relaciones_activas(True) is True
    assert _relaciones_activas(False) is False
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    assert _relaciones_activas(True) is False             # el entorno apaga
    monkeypatch.setenv("LEGERE_RELACIONES", "1")
    assert _relaciones_activas(False) is True             # y enciende
    monkeypatch.setenv("LEGERE_RELACIONES", "  ")
    assert _relaciones_activas(True) is True              # vacía: decide el parámetro


def test_pagina_de_tipos_trae_defaults():
    pagina = _pagina([])
    assert pagina.bloques == [] and pagina.campos == []
    otra = _pagina([])
    pagina.bloques.append("x")
    assert otra.bloques == []                             # default_factory por instancia


def test_analizar_pdf_nativo_aplica_relaciones_sin_modelos(tmp_path, monkeypatch):
    """El PDF nativo CON geometría medida (pdfium) produce bloques relacionales
    sin tocar ningún modelo; el JSON canónico sigue serializable."""
    pikepdf = pytest.importorskip("pikepdf")
    from legereocr import Legere

    ruta = tmp_path / "nativo.pdf"
    texto = ("El contratista se obliga a cumplir el objeto contractual "
             "pactado en la clausula primera del presente contrato.")
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pagina = pdf.pages[-1]
        fuente = pdf.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        pagina.Contents = pdf.make_indirect(pikepdf.Stream(
            pdf, ("BT /F1 11 Tf 72 700 Td (" + texto + ") Tj ET").encode("cp1252")))
        pdf.save(ruta)

    monkeypatch.delenv("LEGERE_RELACIONES", raising=False)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1)
    doc = ocr.analizar(ruta)
    assert doc.paginas[0].origen_texto == "nativo"
    # Geometría nativa (ago 2026): la capa relacional ahora SÍ ve las nativas —
    # la única línea del fixture produce su bloque, sin tocar ningún ONNX.
    assert len(doc.paginas[0].bloques) >= 1
    assert all(b.caja[2] > b.caja[0] for b in doc.paginas[0].bloques)
    # el JSON canónico sigue siendo serializable con los campos nuevos
    from dataclasses import asdict
    json.dumps(asdict(doc))


# ----------------------------- e2e con modelos (slow) -----------------------------

def _render_formulario(tmp_path: Path) -> tuple[Path, list[tuple[str, str]]]:
    """Imagen PIL de formulario sintético: 6 pares etiqueta/valor + título + párrafo."""
    from PIL import Image, ImageDraw, ImageFont

    pares = [("Referencia", "AZ-9912"), ("Serie", "202600000926"),
             ("Cantidad", "42 unidades"), ("Folio", "123-B"),
             ("Registro", "77-KQ-21"), ("Modelo", "K-2000")]
    img = Image.new("RGB", (1400, 1000), "white")
    dibujo = ImageDraw.Draw(img)
    grande = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 56)
    normal = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 34)
    dibujo.text((400, 50), "FICHA DE REGISTRO", fill="black", font=grande)
    for i, (etiqueta, valor) in enumerate(pares):
        y = 200 + i * 90
        dibujo.text((100, y), f"{etiqueta}:", fill="black", font=normal)
        dibujo.text((700, y), valor, fill="black", font=normal)
    ruta = tmp_path / "formulario.png"
    img.save(ruta)
    return ruta, pares


@pytest.mark.slow
@requiere_modelos
def test_e2e_formulario_sintetico_sale_con_campos(tmp_path):
    from legereocr import Legere

    ruta, pares = _render_formulario(tmp_path)
    doc = Legere(perfil="minimo", modelos_dir=MODELOS).analizar(ruta)
    pagina = doc.paginas[0]
    assert pagina.bloques, "analizar() debe rellenar bloques por defecto"
    assert any(b.tipo == "titulo" for b in pagina.bloques)

    detectados = {c.etiqueta: c.valor for c in pagina.campos}
    aciertos = sum(1 for etiqueta, valor in pares
                   if detectados.get(etiqueta) == valor)
    assert aciertos >= 5, f"solo {aciertos}/6 pares: {detectados!r}"
    for campo in pagina.campos:
        assert isinstance(campo, Campo)
        assert 0.0 < campo.confianza <= 1.0
        assert campo.caja_valor[0] > campo.caja_etiqueta[0]

    # con relaciones=False no se rellenan
    doc_sin = Legere(perfil="minimo", modelos_dir=MODELOS).analizar(
        ruta, relaciones=False)
    assert doc_sin.paginas[0].bloques == []
    assert doc_sin.paginas[0].campos == []


def _pdf_real() -> Path | None:
    evidencia = RAIZ / "benchmark" / "humo" / "resultado.json"
    if not evidencia.exists():
        return None
    ruta = Path(json.loads(evidencia.read_text(encoding="utf-8"))["pdf"])
    return ruta if ruta.is_file() else None


@pytest.mark.slow
@requiere_modelos
@pytest.mark.skipif(_pdf_real() is None,
                    reason="falta benchmark/humo/resultado.json: corre scripts/humo.py antes")
def test_e2e_acta_del_humo_sale_con_campos():
    """El acta del humo: las parejas etiqueta/valor de su layout salen como Campos.

    Sin citar contenido real en este archivo versionable: se verifica
    estructura (hay campos, con cajas coherentes y texto presente en las
    líneas de la página) y el detalle se imprime para el informe (-rA).
    """
    from legereocr import Legere

    doc = Legere(perfil="minimo", modelos_dir=MODELOS).analizar(
        _pdf_real(), paginas=slice(0, 1))
    pagina = doc.paginas[0]
    assert pagina.bloques, "el acta debe producir bloques"
    tipos = {b.tipo for b in pagina.bloques}
    assert "campo_formulario" in tipos, f"tipos presentes: {tipos}"
    assert len(pagina.campos) >= 5, (
        f"el acta trae pares etiqueta/valor: solo {len(pagina.campos)} campos")

    texto_pagina = " ".join(linea.texto for linea in pagina.lineas)
    for campo in pagina.campos:
        assert campo.etiqueta and campo.valor
        assert campo.etiqueta.rstrip(":") in texto_pagina
        x0, y0, x1, y1 = campo.caja_etiqueta
        assert 0 <= x0 < x1 <= pagina.ancho and 0 <= y0 < y1 <= pagina.alto

    print(f"acta del humo: {len(pagina.bloques)} bloques {sorted(tipos)}, "
          f"{len(pagina.campos)} campos: "
          + "; ".join(f"{c.etiqueta!r}={c.valor!r}({c.confianza:.2f})"
                      for c in pagina.campos[:12]))


# ----------------- cuadrícula fusionada con formulario (auditoría R02) -----------------


def _formulario_con_cuadricula() -> list[Linea]:
    lineas = []
    for i, (e, v) in enumerate([("Nombre", "Ana Ejemplo"), ("Ciudad", "Villa Ejemplo")]):
        y = 100 + 50 * i
        lineas += [L(e, 150, y, 270, y + 40), L(v, 600, y, 900, y + 40)]
    # tabla pegada al formulario (se funde en el mismo bloque): título de una
    # celda, tres filas de tres columnas y un TOTAL con dos celdas
    lineas.append(L("TABLA", 150, 215, 400, 255))
    for r, fila in enumerate([("Item uno", "2", "100"), ("Item dos", "3", "250"),
                              ("Item tres", "1", "75")]):
        y = 265 + 50 * r
        lineas += [L(t, 150 + 267 * k, y, 300 + 267 * k, y + 40) for k, t in enumerate(fila)]
    lineas += [L("TOTAL", 150, 415, 280, 455), L("425", 684, 415, 760, 455)]
    return lineas


def test_celdas_de_cuadricula_no_son_pares_etiqueta_valor():
    campos = detectar_campos(agrupar(_formulario_con_cuadricula(), 1000, 1400))

    assert {(c.etiqueta, c.valor) for c in campos} == {
        ("Nombre", "Ana Ejemplo"), ("Ciudad", "Villa Ejemplo")}


@pytest.mark.parametrize("falta", ["1", "Item uno", "100"])
def test_celda_vacia_o_dudosa_no_rompe_la_cuadricula(falta):
    # una celda bajo el umbral sale de las confiables: la fila queda con 2 de 3 columnas
    # (con el reescalado, el «1» de la tabla se leía a conf 0.38 y la tabla daba 4 pares)
    lineas = [ln for ln in _formulario_con_cuadricula() if ln.texto != falta]
    campos = detectar_campos(agrupar(lineas, 1000, 1400))

    assert {(c.etiqueta, c.valor) for c in campos} == {
        ("Nombre", "Ana Ejemplo"), ("Ciudad", "Villa Ejemplo")}


def test_digito_de_celda_con_caja_baja_no_parte_la_tabla():
    # con det_v6_tiny en una página degradada el «3» salía con caja de 0.5x el cuerpo:
    # el ratio de alturas lo sacaba del bloque, la tabla quedaba en tres bloques y
    # cada trozo daba pares (Item uno=2, Item tres=75, TOTAL=425)
    lineas = [L("3", ln.caja[0], ln.caja[1] + 10, ln.caja[2], ln.caja[3] - 10)
              if ln.texto == "3" else ln for ln in _formulario_con_cuadricula()]
    bloques = agrupar(lineas, 1000, 1400)
    campos = detectar_campos(bloques)

    assert len(bloques) == 1
    assert {(c.etiqueta, c.valor) for c in campos} == {
        ("Nombre", "Ana Ejemplo"), ("Ciudad", "Villa Ejemplo")}


def test_numero_bajo_junto_a_un_titulo_no_entra_en_su_bloque():
    # la excepción del token corto es para bloques de cuerpo: el título conserva su bloque
    lineas = [L("INFORME ANUAL", 300, 40, 700, 110), L("3", 900, 65, 915, 85)]
    lineas += [L(f"linea de cuerpo numero {i}", 150, 150 + 50 * i, 800, 190 + 50 * i)
               for i in range(4)]
    bloques = agrupar(lineas, 1000, 1400)

    assert bloques[0].tipo == "titulo"
    assert [ln.texto for ln in bloques[0].lineas] == ["INFORME ANUAL"]


def test_formulario_de_dos_columnas_no_se_vuelve_cuadricula():
    # filas de 2 segmentos sin una fila base de 3 columnas: siguen siendo pares
    lineas = []
    for i, (e, v) in enumerate([("Nombre", "Ana"), ("Ciudad", "Villa"), ("Estado", "Activo")]):
        y = 100 + 50 * i
        lineas += [L(e, 150, y, 270, y + 40), L(v, 600, y, 900, y + 40)]
    campos = detectar_campos(agrupar(lineas, 1000, 1400))

    assert {(c.etiqueta, c.valor) for c in campos} == {
        ("Nombre", "Ana"), ("Ciudad", "Villa"), ("Estado", "Activo")}


@pytest.mark.slow
@requiere_modelos
@pytest.mark.parametrize("variante", ["largos", "sin_dos_puntos+tabla_titulo_total"])
def test_e2e_formulario_renderizado_con_tabla_da_solo_sus_pares(tmp_path, variante):
    import importlib.util
    from legereocr import Legere
    import random

    spec = importlib.util.spec_from_file_location(
        "ocr_en_bucle", RAIZ / "benchmark" / "relaciones" / "ocr_en_bucle.py")
    bucle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bucle)
    imagen, gt = bucle.pagina(variante, random.Random(42))
    ruta = tmp_path / "pagina.png"
    imagen.save(ruta)

    pagina = Legere(perfil="minimo", modelos_dir=MODELOS).analizar(str(ruta)).paginas[0]

    pred = {(bucle._norm_rotulo(c.etiqueta), bucle._norm_valor(c.valor)) for c in pagina.campos}
    ref = {(bucle._norm_rotulo(e), bucle._norm_valor(v)) for e, v in gt}
    assert pred == ref


# ---------------- falsos pares: encabezado de tabla y frase con ':' ----------------


def _factura_con_encabezado_alineado_a_la_derecha() -> list[Linea]:
    """Pares reales + tabla cuyo encabezado 'Total' (alineado a la derecha) no
    comparte borde izquierdo con las cifras: geometría de la factura de ejemplo."""
    lineas = [L("Fecha:", 100, 300, 300, 344), L("15/03/2026", 500, 296, 800, 342),
              L("Cliente:", 100, 370, 300, 414), L("Acme Muestra Ltda.", 500, 365, 900, 412),
              L("NIT:", 100, 425, 300, 469), L("800.765.432-1", 500, 424, 800, 465),
              L("Contrato:", 100, 485, 300, 529), L("202600000926", 500, 477, 800, 522)]
    lineas += [L("Ítem", 110, 560, 190, 612), L("Descripción", 280, 554, 600, 607),
               L("Cant.", 926, 560, 1000, 609), L("V. unitario", 1150, 561, 1330, 617),
               L("Total", 1496, 569, 1580, 621)]
    filas = [("1", "Resmas de papel", "40", "$21.500", "$ 860.000"),
             ("2", "Tóner láser", "6", "$ 289.000", "$1.734.000"),
             ("3", "Carpetas", "120", "$ 1.850", "$ 222.000")]
    xs = [(120, 140), (280, 560), (960, 1000), (1190, 1290), (1420, 1520)]
    for k, fila in enumerate(filas):
        y = 633 + 70 * k
        lineas += [L(t, x0 + 10 * (k % 2), y, x1 + 10 * (k % 2), y + 48)
                   for t, (x0, x1) in zip(fila, xs)]
    return lineas


def test_encabezado_de_tabla_no_es_par_etiqueta_valor():
    campos = detectar_campos(agrupar(_factura_con_encabezado_alineado_a_la_derecha(), 1700, 1400))
    pares = {(c.etiqueta, c.valor) for c in campos}
    assert ("Cliente", "Acme Muestra Ltda.") in pares
    assert ("Contrato", "202600000926") in pares
    etiquetas = {c.etiqueta for c in campos}
    assert not etiquetas & {"Ítem", "Cant.", "Descripción", "V. unitario", "Total"}


def test_frase_con_dos_puntos_en_medio_no_es_campo():
    lineas = [L("Observaciones:", 100, 100, 400, 150),
              L("Entrega en la sede principal.", 100, 160, 700, 210),
              L("Esta factura es un documento de ejemplo: todos sus datos son ficticios.",
                100, 220, 900, 270)]
    etiquetas = {c.etiqueta for c in detectar_campos(agrupar(lineas, 1000, 1400))}
    assert "Observaciones" in etiquetas
    assert not any(e.startswith("Esta factura") for e in etiquetas)


def test_etiqueta_larga_con_valor_en_mayuscula_sigue_siendo_campo():
    lineas = [L("Número de identificación del contratista: 900123456", 100, 100, 900, 150),
              L("Plazo: diez meses", 100, 160, 500, 210)]
    campos = {c.etiqueta: c.valor for c in detectar_campos(agrupar(lineas, 1000, 1400))}
    assert campos.get("Número de identificación del contratista") == "900123456"
    assert campos.get("Plazo") == "diez meses"


def test_etiqueta_larga_con_valor_en_minuscula_sin_punto_sigue_siendo_campo():
    lineas = [L("Plazo de ejecución del contrato: diez (10) meses", 100, 100, 900, 150),
              L("Lugar de entrega de los bienes: sede principal", 100, 160, 900, 210)]
    campos = {c.etiqueta: c.valor for c in detectar_campos(agrupar(lineas, 1000, 1400))}
    assert campos.get("Plazo de ejecución del contrato") == "diez (10) meses"
    assert campos.get("Lugar de entrega de los bienes") == "sede principal"
