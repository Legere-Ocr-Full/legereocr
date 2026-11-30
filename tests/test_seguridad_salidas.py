"""Auditoría DEFENSIVA del VECTOR 2: inyección en las salidas estructuradas.

El texto OCR proviene de documentos HOSTILES (entrada de terceros, no confiable)
y se incrusta en formatos que OTROS abren — hOCR/ALTO en un navegador o visor
XML, CSV en Excel/Sheets, Markdown en GitHub/VS Code. Si la salida no escapa el
texto, el atacante ejecuta código en el cliente:

* **hOCR (XHTML) / ALTO (XML)**: ``<script>``, ``<``/``>``/``&`` sin escapar →
  XSS al abrir el hOCR; comillas sin escapar en un atributo → ruptura/inyección
  de atributo; ``]]>`` solo importa dentro de CDATA (no usamos CDATA).
* **CSV de tablas**: una celda cuyo PRIMER carácter es ``= + - @`` (o TAB/CR/LF)
  la ejecuta Excel/Sheets como fórmula (CSV/formula injection, OWASP) — incluida
  la ejecución de comandos vía DDE (``=cmd|' /C calc'!A0``).
* **Markdown**: HTML embebido (``<script>``/``<img onerror>``) que el
  renderizador pasa tal cual, enlaces ``[x](javascript:...)``, y ``|`` que rompe
  las tablas Markdown.

Cada test demuestra DOS cosas: (a) el ataque queda neutralizado AHORA y (b) el
uso legítimo sigue intacto (sin sobre-escapar texto inocente). Los payloads son
sintéticos; nada de documentos reales (privacidad). Resultado de la auditoría:

* hOCR/ALTO: NO eran vulnerables (ya usaban ``xml.sax.saxutils.escape`` para el
  contenido y comillado de atributos) — estos tests fijan esa garantía como
  regresión.
* CSV: ERA vulnerable — corregido (saneo de fórmulas, por defecto activo).
* Markdown: ERA vulnerable al HTML/enlaces activos — corregido (neutralización
  de ``<``/``>``/``[``). El ``|`` en celdas ya se escapaba.
"""

from __future__ import annotations

import html as _html
import re
import xml.etree.ElementTree as ET

import pytest

from legereocr.salidas.alto import NS, alto
from legereocr.salidas.hocr import hocr
from legereocr.salidas.markdown import _texto_md, markdown_pagina
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import (Bloque, Campo, Documento, Linea, Pagina, Palabra,
                             Transformacion)

X = "{http://www.w3.org/1999/xhtml}"
A = "{" + NS + "}"

# Renderizador CommonMark real (markdown-it-py) para el PoC de Markdown: lo
# importante no es el SOURCE markdown sino el HTML que un cliente ejecutaría.
# Se usa en modo PERMISIVO (html=True: pasa el HTML embebido) — el peor caso.
md_it = pytest.importorskip("markdown_it",
                            reason="markdown-it-py no instalado (PoC de render)")


# ------------------------------ constructores ------------------------------

def _palabra(texto, x0=10.0, x1=100.0, y0=10.0, y1=40.0, conf=0.9):
    return Palabra(texto=texto, caja=(x0, y0, x1, y1), confianza=conf)


def _linea(texto, caja=(10.0, 10.0, 300.0, 40.0), conf=0.9, palabras=None):
    return Linea(texto=texto, caja=caja, confianza=conf, palabras=palabras or [])


def _pagina(lineas, ancho=1000, alto=1400, origen="ocr"):
    return Pagina(indice=0, ancho=ancho, alto=alto, lineas=lineas,
                  transformacion=Transformacion(), origen_texto=origen)


def _doc(paginas, ruta="doc_sintetico.pdf"):
    return Documento(paginas=paginas, ruta=ruta, version_pipeline="0.0-test")


def _tabla(encabezados, registros, **kw):
    return Tabla(region=(0, 0, 100, 100), confianza_region=0.9,
                 n_filas=len(registros) + 1, n_columnas=len(encabezados),
                 celdas=[], encabezados=list(encabezados),
                 registros=[dict(r) for r in registros], **kw)


def _tags_html_activos(html: str) -> set[str]:
    """Nombres de etiquetas HTML REALES en la cadena (no las entidades escapadas).

    ``&lt;script&gt;`` NO cuenta: es texto inerte. Solo cuenta un ``<script`` de
    verdad. ``<p>`` es legítimo (lo añade el renderizador al envolver párrafos).
    """
    return {t.lower() for t in re.findall(r"<\s*([a-zA-Z][a-zA-Z0-9]*)", html)}


# Payloads hostiles reutilizables (sintéticos).
_PAYLOADS_HTML = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "<iframe src=//evil></iframe>",
    "<svg/onload=alert(1)>",
    "<a href=javascript:alert(1)>x</a>",
]
_PAYLOAD_LINK = "[pulsa aquí](javascript:alert(document.cookie))"


# ============================================================================
# VECTOR 2.1 — hOCR (XHTML) y ALTO (XML): escape de contenido Y de atributos
# ============================================================================

def test_hocr_neutraliza_script_y_no_se_rompe():
    """``<script>`` en una palabra sale como TEXTO escapado, no como elemento;
    el hOCR sigue siendo XHTML bien formado (parsea con xml.etree)."""
    pal = _palabra("<script>alert(1)</script>")
    linea = _linea("<script>alert(1)</script>", palabras=[pal])
    salida = hocr(_doc([_pagina([linea])]))

    raiz = ET.fromstring(salida)                 # (a) no se rompe ni inyecta
    # (b) el <script> viaja escapado en el TEXTO de la palabra, no como tag
    palabras = [e for e in raiz.iter() if e.get("class") == "ocrx_word"]
    assert palabras and palabras[0].text == "<script>alert(1)</script>"
    assert "<script>" not in salida and "&lt;script&gt;" in salida
    # ningún elemento <script> real existe en el árbol
    assert not list(raiz.iter(f"{X}script"))


def test_hocr_payload_en_atributo_no_rompe_comillas():
    """Texto con comilla doble + intento de inyectar un atributo: el hOCR mete
    el texto en CONTENIDO (escapado), y la ruta/sistema en atributos comillados
    — el documento sigue bien formado y no aparece atributo ajeno."""
    breakout = 'x" onmouseover="alert(1)'
    pal = _palabra(breakout)
    linea = _linea(breakout, palabras=[pal])
    # comillas hostiles también en la ruta (va a <title> y a la prop image)
    doc = _doc([_pagina([linea])], ruta='acta " mala & <x>.pdf')
    raiz = ET.fromstring(hocr(doc))              # bien formado pese a todo

    palabras = [e for e in raiz.iter() if e.get("class") == "ocrx_word"]
    assert palabras[0].text == breakout          # texto íntegro
    # no se inyectó ningún atributo onmouseover en NINGÚN elemento
    assert not any("onmouseover" in (k or "")
                   for e in raiz.iter() for k in e.attrib)


def test_hocr_caracteres_xml_y_cierre_cdata():
    """``< > & " ]]>`` en el texto: todos escapados/inertes (no usamos CDATA,
    así que ``]]>`` es texto normal con el ``>`` escapado)."""
    crudo = 'a < b > c & d " e ]]> f'
    pal = _palabra(crudo)
    raiz = ET.fromstring(hocr(_doc([_pagina([_linea(crudo, palabras=[pal])])])))
    palabra = [e for e in raiz.iter() if e.get("class") == "ocrx_word"][0]
    assert palabra.text == crudo                 # round-trip exacto al parsear
    salida = hocr(_doc([_pagina([_linea(crudo, palabras=[pal])])]))
    assert "]]>" not in salida                   # el '>' del cierre va escapado


def test_alto_neutraliza_script_en_atributo_content():
    """ALTO mete el texto en el atributo ``CONTENT`` — debe ir comillado: un
    ``<script>`` o una comilla NO deben romper el XML ni inyectar atributos."""
    payload = '<script>alert(1)</script>" x="y'
    pal = _palabra(payload)
    raiz = ET.fromstring(alto(_doc([_pagina([_linea(payload, palabras=[pal])])])))
    strings = list(raiz.iter(f"{A}String"))
    assert strings and strings[0].get("CONTENT") == payload   # íntegro
    assert not list(raiz.iter(f"{A}script"))                  # sin elemento script
    # no se coló un atributo 'x' inyectado por la comilla
    assert all("x" not in s.attrib for s in raiz.iter(f"{A}String"))


def test_alto_filename_y_software_hostiles_no_rompen():
    """Ruta y versión con ``< > & "`` van escapadas; el ALTO sigue bien formado
    y los valores se recuperan tal cual al parsear."""
    doc = Documento(paginas=[_pagina([_linea("ok")])],
                    ruta='archivo <malo> & "raro".pdf',
                    version_pipeline='1.0 <x> & "y"')
    raiz = ET.fromstring(alto(doc))
    nombre = raiz.find(f"{A}Description/{A}sourceImageInformation/{A}fileName")
    assert nombre.text == 'archivo <malo> & "raro".pdf'
    version = raiz.find(f"{A}Description/{A}OCRProcessing/{A}ocrProcessingStep/"
                        f"{A}processingSoftware/{A}softwareVersion")
    assert version.text == '1.0 <x> & "y"'


def test_hocr_alto_texto_legitimo_intacto():
    """El escape no debe tocar texto inocente (acentos, símbolos comunes)."""
    legitimo = "Cláusula 5ª: el valor es de $1.000.000 (IVA incluido) — 50%"
    pal = _palabra(legitimo)
    linea = _linea(legitimo, palabras=[pal])
    raiz_h = ET.fromstring(hocr(_doc([_pagina([linea])])))
    assert [e for e in raiz_h.iter()
            if e.get("class") == "ocrx_word"][0].text == legitimo
    raiz_a = ET.fromstring(alto(_doc([_pagina([_linea(legitimo, palabras=[pal])])])))
    assert list(raiz_a.iter(f"{A}String"))[0].get("CONTENT") == legitimo


# ============================================================================
# VECTOR 2.2 — CSV de tablas: inyección de fórmulas (OWASP CSV injection)
# ============================================================================

def _celdas_csv(csv_texto: str) -> list[str]:
    import csv as _csv
    import io
    return [c for fila in _csv.reader(io.StringIO(csv_texto)) for c in fila]


def test_csv_formula_injection_bloqueada():
    """Celdas con ``= + - @`` (encabezado y valores) se prefijan con apóstrofo:
    al parsear el CSV, NINGUNA celda empieza ya por un disparador de fórmula.
    Incluye el clásico DDE de ejecución de comandos."""
    tabla = _tabla(
        ["=cmd|' /C calc'!A0", "NORMAL"],
        [{"=cmd|' /C calc'!A0": "=1+1", "NORMAL": "+1+1"},
         {"=cmd|' /C calc'!A0": "@SUM(A1)", "NORMAL": "-2+3"},
         {"=cmd|' /C calc'!A0": "=HYPERLINK(0)", "NORMAL": "texto"}])
    salida = tabla.csv()                          # default: saneo activo

    disparadores = ("=", "+", "-", "@", "\t", "\r", "\n")
    for celda in _celdas_csv(salida):
        assert not (celda and celda[0] in disparadores), \
            f"celda ejecutable tras saneo: {celda!r}"
    # el saneo es un PREFIJO: el contenido original sigue ahí, solo desactivado
    assert "'=cmd|' /C calc'!A0" in salida
    assert "'=1+1" in salida and "'+1+1" in salida and "'@SUM(A1)" in salida


def test_csv_valores_legitimos_intactos():
    """Montos, NITs, fechas y texto normal NO se tocan (``$`` no es disparador;
    ``-`` solo dispara como PRIMER carácter, no dentro de una fecha o NIT)."""
    tabla = _tabla(
        ["ITEM", "VALOR", "NIT", "FECHA"],
        [{"ITEM": "Servicio de aseo", "VALOR": "$1.500.000",
          "NIT": "900.123.456-7", "FECHA": "2026-04-01"}])
    celdas = _celdas_csv(tabla.csv())
    for esperado in ("Servicio de aseo", "$1.500.000",
                     "900.123.456-7", "2026-04-01"):
        assert esperado in celdas, f"valor legítimo alterado: {esperado!r}"


def test_csv_separador_y_comillas_siguen_rfc4180():
    """El saneo no rompe el comillado RFC 4180: una celda con coma/comilla/salto
    se sigue comillando bien y el round-trip por csv.reader la recupera."""
    tabla = _tabla(
        ["A", "B"],
        [{"A": 'tiene, coma y "comillas"', "B": "linea1\nlinea2"}])
    filas = list(__import__("csv").reader(
        __import__("io").StringIO(tabla.csv())))
    assert filas[1][0] == 'tiene, coma y "comillas"'
    assert filas[1][1] == "linea1\nlinea2"


def test_csv_saneo_desactivable_y_no_altera_json_ni_markdown():
    """``sanear_formulas=False`` respeta el crudo (opt-out documentado), y el
    saneo del CSV JAMÁS toca ``registros`` (JSON) ni ``markdown``."""
    tabla = _tabla(["COL"], [{"COL": "=1+1"}])
    assert tabla.csv(sanear_formulas=False) == "COL\n=1+1\n"
    assert tabla.csv().splitlines()[1] == "'=1+1"     # saneado por defecto
    # las otras serializaciones conservan el valor original
    assert tabla.registros[0]["COL"] == "=1+1"
    assert "'=1+1" not in tabla.markdown()
    assert "=1+1" in tabla.markdown()


def test_csv_prefijo_configurable():
    """El prefijo de saneo es configurable (apóstrofo o espacio, técnica OWASP)."""
    tabla = _tabla(["COL"], [{"COL": "=1+1"}])
    assert tabla.csv(prefijo=" ").splitlines()[1] == " =1+1"


# ============================================================================
# VECTOR 2.3 — Markdown: HTML activo, enlaces javascript: y pipes en tablas
# ============================================================================

# Etiquetas que el renderizador genera a partir del Markdown que NOSOTROS
# emitimos (no del payload): párrafos, énfasis de los campos ``**x**``, títulos
# ``#`` y las tablas GFM. Que aparezcan es correcto; lo que se audita es que el
# PAYLOAD no añada NINGUNA otra (script/img/iframe/svg/a...).
_TAGS_LEGITIMAS = {"p", "br", "strong", "em", "h1", "h2", "h3", "ul", "ol", "li",
                   "table", "thead", "tbody", "tr", "th", "td", "hr"}


def _render(md_source: str) -> str:
    """HTML que un cliente vería, en el modo MÁS permisivo (GFM + HTML embebido).

    ``html=True`` pasa el HTML crudo tal cual (el peor caso: así un ``<script>``
    sin neutralizar SÍ se ejecutaría) y ``enable("table")`` activa las tablas
    GFM — la combinación que usa, por ejemplo, un visor de Markdown de escritorio.
    """
    return (md_it.MarkdownIt("commonmark", {"html": True})
            .enable("table").render(md_source))


def test_markdown_html_embebido_se_neutraliza_en_campos():
    """``<script>``/``<img onerror>`` en un valor de campo NO produce HTML activo
    al renderizar; solo el ``<p>`` legítimo del párrafo."""
    lineas = [
        _linea("Nota:", caja=(100, 200, 200, 230)),
        _linea("<script>alert(1)</script>", caja=(400, 202, 900, 232)),
        _linea("Logo:", caja=(100, 250, 200, 280)),
        _linea("<img src=x onerror=alert(1)>", caja=(400, 252, 900, 282)),
    ]
    md = markdown_pagina(_pagina(lineas))
    activos = _tags_html_activos(_render(md))
    assert activos <= _TAGS_LEGITIMAS, \
        f"HTML activo inyectado: {activos - _TAGS_LEGITIMAS}"
    assert "<script" not in md and "&lt;script&gt;" in md


def test_markdown_enlace_javascript_no_forma_link():
    """``[x](javascript:...)`` en el texto NO debe convertirse en un ``<a>``
    clicable: el ``[`` se escapa (``\\[``), rompiendo la sintaxis de enlace."""
    linea = _linea(_PAYLOAD_LINK, caja=(100, 200, 900, 232))
    # como campo libre dentro de un párrafo
    md = markdown_pagina(_pagina([linea]))
    assert "\\[" in md                            # el corchete quedó escapado
    activos = _tags_html_activos(_render(md))
    assert "a" not in activos, "se formó un enlace desde texto hostil"


@pytest.mark.parametrize("payload", _PAYLOADS_HTML + [_PAYLOAD_LINK])
def test_markdown_payload_en_celda_de_tabla_inerte(payload):
    """Cada payload hostil dentro de una celda de tabla (vía Pagina.tablas):
    la tabla Markdown se renderiza sin etiquetas activas ni enlaces js."""
    pagina = _pagina([_linea("x", caja=(0, 0, 10, 10))])
    pagina.tablas = [{
        "caja": (0.0, 0.0, 10.0, 10.0),
        "encabezados": ["COL"],
        "registros": [{"COL": payload}],
    }]
    md = markdown_pagina(pagina)
    activos = _tags_html_activos(_render(md))
    assert activos <= _TAGS_LEGITIMAS, \
        f"activo inyectado por el payload: {activos - _TAGS_LEGITIMAS}"


def test_markdown_pipe_en_celda_no_rompe_la_tabla():
    """Un ``|`` en el contenido de una celda se escapa: la tabla conserva sus
    columnas (el render produce exactamente 1 columna, no 2)."""
    pagina = _pagina([_linea("x", caja=(0, 0, 10, 10))])
    pagina.tablas = [{
        "caja": (0.0, 0.0, 10.0, 10.0),
        "encabezados": ["COL"],
        "registros": [{"COL": "a|b|c"}],
    }]
    md = markdown_pagina(pagina)
    assert "a\\|b\\|c" in md
    html = _render(md)
    # una sola celda de datos: el pipe NO partió la fila en varias columnas
    assert html.count("<td>") == 1
    # y el texto visible recupera el pipe literal
    assert "a|b|c" in _html.unescape(re.sub(r"<[^>]+>", "", html))


def test_markdown_titulo_lista_y_parrafo_neutralizan_html():
    """El HTML hostil se neutraliza también en títulos, listas y párrafos
    (todas las superficies de texto, no solo los campos)."""
    # título grande (#), lista con viñeta, y un párrafo
    lineas = [
        _linea("TITULO <b>X</b>", caja=(300, 40, 700, 110)),       # título
        _linea("• item <iframe>malo</iframe>", caja=(100, 300, 700, 340)),
        _linea("parrafo con <script>alert(1)</script> embebido y mas texto "
               "para que fluya como bloque parrafo normal aqui",
               caja=(100, 500, 950, 540)),
    ]
    md = markdown_pagina(_pagina(lineas))
    activos = _tags_html_activos(_render(md))
    assert activos <= _TAGS_LEGITIMAS, \
        f"activo inyectado: {activos - _TAGS_LEGITIMAS}"
    assert "<script" not in md and "<iframe" not in md and "<b>" not in md


def test_markdown_pagina_nativa_tambien_neutraliza():
    """La capa de texto nativa de un PDF malicioso también es hostil: se
    neutraliza igual que el OCR (no se confía en el origen)."""
    nativa = _pagina([_linea("<script>alert(1)</script>", caja=(0, 0, 0, 0))],
                     origen="nativo")
    md = markdown_pagina(nativa)
    assert "<script" not in md and "&lt;script&gt;" in md
    assert "script" not in _tags_html_activos(_render(md))


def test_markdown_texto_legitimo_renderiza_correcto():
    """La neutralización NO sobre-escapa: el texto legítimo se ve correcto al
    renderizar (los caracteres reales, no entidades visibles)."""
    fuente = "Valor 5 < 10 & precio > 0; total $1.000.000 (incl. IVA)"
    neutral = _texto_md(fuente)
    visible = _html.unescape(re.sub(r"<[^>]+>", "", _render(neutral))).strip()
    assert visible == fuente


def test_markdown_estructura_propia_no_se_escapa():
    """Los caracteres ESTRUCTURALES que el módulo genera (``#``, ``**``, ``-``,
    ``|``) deben seguir activos: una página tipo produce el Markdown esperado."""
    lineas = [
        _linea("INFORME", caja=(300, 40, 700, 110)),               # título → #
        _linea("Codigo:", caja=(100, 200, 220, 230)),
        _linea("XY-77", caja=(400, 202, 520, 232)),                # campo
    ]
    md = markdown_pagina(_pagina(lineas))
    assert "# INFORME" in md                      # el '#' del título vive
    assert "**Codigo:** XY-77" in md              # el '**' del campo vive


# ----- VECTOR 2.4 — Markdown: ruptura de la valla del bloque monoespaciado -----
#
# Camino NO cubierto por los tests anteriores (todos pasan por ``_texto_md``,
# que escapa ``<``/``>``/``[``): un bloque tipado ``tabla`` SIN estructura de
# nivel 3 (``legere markdown`` sin ``--tablas``, o sin los modelos de tablas)
# cae a ``_render_monoespaciado``, que envuelve el texto OCR CRUDO en una valla
# ```` ```text ````. Un atacante controla el texto y la geometría de la rejilla:
# una celda cuyo texto es ``` y que cae SOLA en su fila visual aterriza como una
# línea ``` a columna 0 — una valla de cierre válida en CommonMark — y el texto
# de las filas siguientes queda FUERA del bloque de código, vivo como HTML.

def _rejilla_tabla_con_valla_y_payload(payload: str):
    """Página con un bloque tipado ``tabla`` que contiene un ``` aislado a col 0.

    Tres filas densas (3 segmentos) fuerzan el tipo ``tabla``; luego una fila
    con SOLO ``` (la línea de cierre de valla) y, debajo, una fila con
    ``payload`` en la columna izquierda (x0=0). Es exactamente la disposición
    del PoC end-to-end (``benchmark/seguridad/_poc_mono2.py``).
    """
    lineas = []
    for i, y in enumerate((100, 160, 220)):
        lineas += [_linea(f"a{i}", caja=(0, y, 100, y + 30)),
                   _linea(f"b{i}", caja=(300, y, 400, y + 30)),
                   _linea(f"c{i}", caja=(500, y, 600, y + 30))]
    lineas.append(_linea("`" * 3, caja=(0, 280, 100, 310)))        # ``` solo, col 0
    lineas += [_linea(payload, caja=(0, 340, 260, 370)),
               _linea("x", caja=(300, 340, 400, 370)),
               _linea("y", caja=(500, 340, 600, 370))]
    return _pagina(lineas)


@pytest.mark.parametrize("payload", [
    "<svg onload=alert(1)>",
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
])
def test_markdown_monoespaciado_no_se_rompe_por_backticks(payload):
    """Un ``` a col 0 dentro del bloque monoespaciado NO cierra la valla: el
    payload de la fila siguiente queda DENTRO del código, inerte (sin tags).

    Antes del fix, ``_render_monoespaciado`` abría con ```` ```text ```` y la
    línea ``` aislada la cerraba → ``<svg onload=...>`` salía como tag vivo
    (XSS confirmado con el render real). Ahora la valla se dimensiona más larga
    que el run de backticks del cuerpo."""
    pagina = _rejilla_tabla_con_valla_y_payload(payload)
    # sanidad: la disposición tipa de verdad un bloque ``tabla`` (si no, el
    # test no estaría ejercitando _render_monoespaciado)
    from legereocr import relaciones
    bloques, _ = relaciones.de_pagina(pagina)
    assert any(b.tipo == "tabla" for b in bloques), "la rejilla no tipó 'tabla'"

    md = markdown_pagina(pagina)
    # El payload sigue como texto LITERAL dentro de la valla (no se escapa el
    # cuerpo monoespaciado: la geometría se conserva). La garantía real es que
    # al RENDERIZAR no nazca ninguna etiqueta activa — el render lo confirma.
    # ``pre``/``code`` son las etiquetas del bloque (nuestra valla), legítimas;
    # lo que se audita es que el PAYLOAD no añada svg/script/img...
    permitidas = _TAGS_LEGITIMAS | {"pre", "code"}
    activos = _tags_html_activos(_render(md))
    assert activos <= permitidas, \
        f"la valla se rompió: HTML activo inyectado {activos - permitidas}"
    # la valla de apertura es más larga que cualquier run de backticks del
    # cuerpo: ninguna línea ``` del cuerpo puede cerrarla
    assert md.startswith("````"), "la valla no creció ante el ``` del cuerpo"


def test_markdown_monoespaciado_legitimo_sigue_en_bloque_de_codigo():
    """Uso legítimo: una tabla sin nivel-3 con contenido normal se sigue
    emitiendo como bloque de código monoespaciado y su layout se conserva."""
    lineas = []
    for i, y in enumerate((100, 160, 220)):
        lineas += [_linea(f"Item {i}", caja=(0, y, 120, y + 30)),
                   _linea(f"{i*10}", caja=(300, y, 360, y + 30)),
                   _linea("OK", caja=(500, y, 560, y + 30))]
    md = markdown_pagina(_pagina(lineas))
    assert md.startswith("```text")               # valla normal de 3 backticks
    assert "Item 0" in md and "Item 2" in md       # contenido íntegro
    # renderiza como <pre><code>, sin etiquetas activas
    html = _render(md)
    assert "<pre>" in html and "<code" in html
    assert _tags_html_activos(html) <= _TAGS_LEGITIMAS | {"pre", "code"}
