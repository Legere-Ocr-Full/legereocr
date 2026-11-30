"""Tests de las vistas hOCR 1.2 y ALTO v4 del JSON canónico.

Tres niveles, como el resto de la suite:

* sin modelos: documentos sintéticos a mano (cajas de aritmética controlada)
  — buena formación XML, invariantes (cajas dentro de la página, concatenación
  de palabras == texto de línea, confianzas en rango), gramática estricta de
  las propiedades hOCR (lo que consumen las herramientas tipo hocr-tools),
  bloques de la capa relacional y goldens byte a byte (``tests/datos/``);
* CLI con PDFs nativos (sin ONNX): ``legere hocr|alto`` reales, stdout y -o;
* e2e real (``slow``): el PDF del humo (scripts/humo.py) — las líneas de alta confianza
  de su evidencia gitignorada deben aparecer en el hOCR con cajas válidas.

Los goldens se regeneran SOLO tras un cambio deliberado de serialización:
``.venv\\Scripts\\python.exe -c "from tests.test_hocr_alto import
_generar_goldens; _generar_goldens()"``
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pikepdf
import pytest

from legereocr.cli import main
from legereocr.salidas.alto import NS, alto
from legereocr.salidas.hocr import CAPACIDADES, hocr
from legereocr.tipos import (Bloque, Documento, Linea, Pagina, Palabra,
                             Transformacion)

RAIZ = Path(__file__).resolve().parent.parent
DATOS = Path(__file__).resolve().parent / "datos"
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

X = "{http://www.w3.org/1999/xhtml}"
A = "{" + NS + "}"

# Gramática de las propiedades hOCR que emitimos (separadas por "; ", cada una
# "clave valor..."): lo mínimo que un consumidor estricto va a parsear.
_GRAMATICA = {
    "bbox": re.compile(r"\d+ \d+ \d+ \d+$"),
    "baseline": re.compile(r"-?\d+(\.\d+)? -?\d+$"),
    "x_wconf": re.compile(r"\d{1,3}$"),
    "image": re.compile(r'"[^"]*"$'),
    "ppageno": re.compile(r"\d+$"),
}


def _pdf_real() -> Path | None:
    """Ruta del PDF escaneado del humo (scripts/humo.py), si hay evidencia."""
    evidencia = RAIZ / "benchmark" / "humo" / "resultado.json"
    if not evidencia.exists():
        return None
    ruta = Path(json.loads(evidencia.read_text(encoding="utf-8"))["pdf"])
    return ruta if ruta.is_file() else None


# ------------------------------ constructores ------------------------------

def hacer_palabra(texto, x0, x1, y0=100.0, y1=130.0, conf=0.97):
    return Palabra(texto=texto, caja=(x0, y0, x1, y1), confianza=conf)


def hacer_linea(texto, caja, palabras=None, conf=0.95, orden=-1):
    return Linea(texto=texto, caja=caja, confianza=conf,
                 palabras=palabras if palabras is not None else [], orden=orden)


def hacer_pagina(lineas, ancho=1000, alto=1400, origen="ocr", indice=0):
    return Pagina(indice=indice, ancho=ancho, alto=alto, lineas=lineas,
                  transformacion=Transformacion(), origen_texto=origen)


def hacer_doc(paginas, ruta="acta_sintetica.pdf"):
    return Documento(paginas=paginas, ruta=ruta, version_pipeline="0.0-test")


def _doc_basico() -> Documento:
    """Página OCR (línea con palabras + línea sin palabras) y página nativa."""
    con_palabras = hacer_linea(
        "Contrato No. 202600000926", (100, 100, 560, 130), conf=0.97, orden=0,
        palabras=[hacer_palabra("Contrato", 100, 260, conf=0.99),
                  hacer_palabra("No.", 270, 320, conf=0.97),
                  hacer_palabra("202600000926", 330, 560, conf=0.95)])
    sin_palabras = hacer_linea("ACTA DE INICIO", (100, 40, 380, 75),
                               conf=0.991, orden=1)
    ocr_pag = hacer_pagina([con_palabras, sin_palabras])
    nativa = hacer_pagina(
        [hacer_linea("Cláusula primera: objeto.", (0.0, 0.0, 0.0, 0.0), conf=1.0),
         hacer_linea("Cláusula segunda: valor.", (0.0, 0.0, 0.0, 0.0), conf=1.0)],
        ancho=850, alto=1100, origen="nativo", indice=1)
    return hacer_doc([ocr_pag, nativa])


def _doc_golden() -> Documento:
    """Documento FIJO de los goldens (no tocar sin regenerarlos a propósito)."""
    return _doc_basico()


def _generar_goldens() -> None:
    """Regenera los goldens tras un cambio DELIBERADO de serialización."""
    (DATOS / "golden.hocr").write_text(hocr(_doc_golden()),
                                       encoding="utf-8", newline="\n")
    (DATOS / "golden_alto.xml").write_text(alto(_doc_golden()),
                                           encoding="utf-8", newline="\n")


# ------------------------------ helpers de parseo ------------------------------

def _propiedades(elemento) -> dict[str, str]:
    """``title="bbox 1 2 3 4; x_wconf 95"`` → ``{"bbox": "1 2 3 4", ...}``."""
    props = {}
    for parte in (elemento.get("title") or "").split("; "):
        clave, _, valor = parte.partition(" ")
        props[clave] = valor
    return props


def _bbox(elemento) -> tuple[int, int, int, int]:
    valores = tuple(int(v) for v in _propiedades(elemento)["bbox"].split())
    assert len(valores) == 4
    return valores


def _por_clase(raiz, clase) -> list:
    return [e for e in raiz.iter() if e.get("class") == clase]


def _texto_de_linea_hocr(linea) -> str:
    return " ".join(p.text or "" for p in linea if p.get("class") == "ocrx_word")


# ============================== hOCR: sin modelos ==============================

def test_hocr_bien_formado_clases_y_metas():
    raiz = ET.fromstring(hocr(_doc_basico()))
    assert raiz.tag == f"{X}html"
    metas = {m.get("name"): m.get("content")
             for m in raiz.iter(f"{X}meta") if m.get("name")}
    assert metas["ocr-system"] == "LegereOCR 0.0-test"
    assert metas["ocr-capabilities"] == CAPACIDADES
    assert metas["ocr-number-of-pages"] == "2"
    # los class names EXACTOS de la spec, en la jerarquía esperada
    paginas = _por_clase(raiz, "ocr_page")
    assert len(paginas) == 2 and all(p.tag == f"{X}div" for p in paginas)
    careas = _por_clase(raiz, "ocr_carea")
    pars = _por_clase(raiz, "ocr_par")
    assert careas and len(careas) == len(pars)
    assert all(c.tag == f"{X}div" for c in careas)
    assert all(p.tag == f"{X}p" for p in pars)
    lineas = _por_clase(raiz, "ocr_line")
    palabras = _por_clase(raiz, "ocrx_word")
    assert lineas and palabras
    assert all(e.tag == f"{X}span" for e in lineas + palabras)
    # ids únicos en todo el documento
    ids = [e.get("id") for e in raiz.iter() if e.get("id")]
    assert len(ids) == len(set(ids))


def test_hocr_gramatica_estricta_de_propiedades():
    """Cada título es 'clave valor' separados por '; ' con la gramática exacta
    (bbox/baseline/x_wconf/image/ppageno): lo que parsean las herramientas."""
    raiz = ET.fromstring(hocr(_doc_basico()))
    con_titulo = [e for e in raiz.iter() if e.get("title")]
    assert con_titulo
    for elemento in con_titulo:
        for parte in elemento.get("title").split("; "):
            clave, _, valor = parte.partition(" ")
            assert clave in _GRAMATICA, f"propiedad desconocida: {parte!r}"
            assert _GRAMATICA[clave].match(valor), f"valor inválido: {parte!r}"


def test_hocr_paginas_y_cajas():
    raiz = ET.fromstring(hocr(_doc_basico()))
    pagina = _por_clase(raiz, "ocr_page")[0]
    props = _propiedades(pagina)
    assert props["image"] == '"acta_sintetica.pdf"'
    assert props["ppageno"] == "0"
    px0, py0, px1, py1 = _bbox(pagina)
    assert (px0, py0, px1, py1) == (0, 0, 1000, 1400)
    # toda caja de carea/par/línea/palabra cae dentro de la página
    for clase in ("ocr_carea", "ocr_par", "ocr_line", "ocrx_word"):
        for elemento in _por_clase(pagina, clase):
            x0, y0, x1, y1 = _bbox(elemento)
            assert px0 <= x0 <= x1 <= px1 and py0 <= y0 <= y1 <= py1, \
                f"{clase} fuera de página: {(x0, y0, x1, y1)}"


def test_hocr_concatenacion_de_palabras_es_el_texto_de_linea():
    raiz = ET.fromstring(hocr(_doc_basico()))
    lineas = _por_clase(raiz, "ocr_line")
    assert len(lineas) == 2                      # la página nativa no emite líneas
    textos = {_texto_de_linea_hocr(linea) for linea in lineas}
    assert textos == {"Contrato No. 202600000926", "ACTA DE INICIO"}


def test_hocr_x_wconf_entero_en_rango():
    raiz = ET.fromstring(hocr(_doc_basico()))
    valores = [_propiedades(p)["x_wconf"] for p in _por_clase(raiz, "ocrx_word")]
    assert valores
    for crudo in valores:
        assert crudo == str(int(crudo))          # entero sin decimales
        assert 0 <= int(crudo) <= 100
    # la confianza 0.99 de "Contrato" viaja como 99
    primera = _por_clase(raiz, "ocrx_word")[0]
    assert _propiedades(primera)["x_wconf"] == "99"


def test_hocr_baseline_estimada_desde_la_caja():
    # línea de 30 px de alto → constante -round(0.2*30) = -6, pendiente 0
    raiz = ET.fromstring(hocr(_doc_basico()))
    linea = _por_clase(raiz, "ocr_line")[0]
    assert _propiedades(linea)["baseline"] == "0 -6"


def test_hocr_pagina_nativa_solo_texto_en_par():
    """Sin cajas no se fabrica geometría: el texto va plano en el ocr_par."""
    raiz = ET.fromstring(hocr(_doc_basico()))
    nativa = _por_clase(raiz, "ocr_page")[1]
    assert not _por_clase(nativa, "ocr_line")
    assert not _por_clase(nativa, "ocrx_word")
    pars = _por_clase(nativa, "ocr_par")
    assert len(pars) == 1
    assert pars[0].get("title") is None          # sin propiedades inventadas
    assert pars[0].text == "Cláusula primera: objeto.\nCláusula segunda: valor."


def test_hocr_palabras_que_no_reconstruyen_caen_a_palabra_unica():
    # texto con DOBLE espacio: " ".join(palabras) != texto → una sola ocrx_word
    linea = hacer_linea("VALOR  TOTAL", (100, 100, 340, 130), conf=0.91,
                        palabras=[hacer_palabra("VALOR", 100, 200),
                                  hacer_palabra("TOTAL", 220, 340)])
    raiz = ET.fromstring(hocr(hacer_doc([hacer_pagina([linea])])))
    palabras = _por_clase(raiz, "ocrx_word")
    assert len(palabras) == 1
    assert palabras[0].text == "VALOR  TOTAL"
    assert _bbox(palabras[0]) == (100, 100, 340, 130)   # caja de la LÍNEA
    assert _propiedades(palabras[0])["x_wconf"] == "91"  # confianza de la línea


def test_hocr_cajas_fuera_de_pagina_se_recortan():
    linea = hacer_linea("BORDE", (-15.3, -4.0, 1090.9, 120.0), conf=0.9)
    raiz = ET.fromstring(hocr(hacer_doc([hacer_pagina([linea],
                                                      ancho=1000, alto=100)])))
    assert _bbox(_por_clase(raiz, "ocr_line")[0]) == (0, 0, 1000, 100)
    assert _bbox(_por_clase(raiz, "ocrx_word")[0]) == (0, 0, 1000, 100)


def test_hocr_confianza_nan_no_revienta():
    linea = hacer_linea("RUIDO", (10, 10, 60, 30), conf=math.nan)
    raiz = ET.fromstring(hocr(hacer_doc([hacer_pagina([linea])])))
    assert _propiedades(_por_clase(raiz, "ocrx_word")[0])["x_wconf"] == "0"


def test_hocr_documento_vacio_y_pagina_sin_lineas():
    vacio = hacer_doc([])
    assert not _por_clase(ET.fromstring(hocr(vacio)), "ocr_page")
    sin_lineas = hacer_doc([hacer_pagina([])])
    raiz = ET.fromstring(hocr(sin_lineas))
    pagina = _por_clase(raiz, "ocr_page")[0]
    assert len(list(pagina)) == 0                # div de página vacío, pero presente


def test_hocr_bloques_de_la_capa_relacional():
    """Una página con ``bloques``
    emite un carea/par por bloque; las líneas no cubiertas van en un bloque
    final (nada se pierde)."""
    l1 = hacer_linea("Título del acta", (100, 40, 400, 70), conf=0.99)
    l2 = hacer_linea("Primer párrafo.", (100, 100, 500, 130), conf=0.97)
    l3 = hacer_linea("Línea suelta.", (100, 200, 420, 230), conf=0.95)
    pagina = hacer_pagina([l1, l2, l3])
    pagina.bloques = [Bloque(tipo="titulo", caja=l1.caja, lineas=[l1]),
                      {"lineas": [l2]}]          # forma dict tolerada

    raiz = ET.fromstring(hocr(hacer_doc([pagina])))
    careas = _por_clase(raiz, "ocr_carea")
    assert len(careas) == 3                      # 2 bloques + las sueltas
    textos = [_texto_de_linea_hocr(linea)
              for carea in careas for linea in _por_clase(carea, "ocr_line")]
    assert textos == ["Título del acta", "Primer párrafo.", "Línea suelta."]
    # el bbox del carea es la unión de sus líneas
    assert _bbox(careas[0]) == (100, 40, 400, 70)


def test_hocr_escapa_xml_en_texto_y_atributos():
    linea = hacer_linea('Valor < "50%" & IVA >', (10, 10, 400, 40), conf=0.9)
    doc = hacer_doc([hacer_pagina([linea])], ruta='acta "rara" & co.pdf')
    salida = hocr(doc)
    raiz = ET.fromstring(salida)                 # bien formado pese a <>&"
    assert _por_clase(raiz, "ocrx_word")[0].text == 'Valor < "50%" & IVA >'


def test_hocr_golden():
    esperado = (DATOS / "golden.hocr").read_text(encoding="utf-8")
    assert hocr(_doc_golden()) == esperado


# ============================== ALTO: sin modelos ==============================

def test_alto_bien_formado_namespace_y_medida():
    raiz = ET.fromstring(alto(_doc_basico()))
    assert raiz.tag == f"{A}alto"
    assert raiz.find(f"{A}Description/{A}MeasurementUnit").text == "pixel"
    assert (raiz.find(f"{A}Description/{A}sourceImageInformation/{A}fileName")
            .text == "acta_sintetica.pdf")
    software = raiz.find(f"{A}Description/{A}OCRProcessing/{A}ocrProcessingStep/"
                         f"{A}processingSoftware")
    assert software.find(f"{A}softwareName").text == "LegereOCR"
    assert software.find(f"{A}softwareVersion").text == "0.0-test"


def test_alto_estructura_y_cajas_dentro_de_pagina():
    raiz = ET.fromstring(alto(_doc_basico()))
    paginas = raiz.findall(f"{A}Layout/{A}Page")
    assert len(paginas) == 2
    pagina = paginas[0]
    assert (pagina.get("ID"), pagina.get("PHYSICAL_IMG_NR")) == ("page_1", "1")
    ancho, alto_pag = int(pagina.get("WIDTH")), int(pagina.get("HEIGHT"))
    assert (ancho, alto_pag) == (1000, 1400)
    espacio = pagina.find(f"{A}PrintSpace")
    assert (espacio.get("HPOS"), espacio.get("VPOS")) == ("0", "0")
    for etiqueta in ("TextBlock", "TextLine", "String"):
        elementos = list(pagina.iter(f"{A}{etiqueta}"))
        assert elementos
        for e in elementos:
            x0, y0 = int(e.get("HPOS")), int(e.get("VPOS"))
            assert 0 <= x0 and 0 <= y0
            assert x0 + int(e.get("WIDTH")) <= ancho
            assert y0 + int(e.get("HEIGHT")) <= alto_pag


def test_alto_contenido_y_wc():
    raiz = ET.fromstring(alto(_doc_basico()))
    pagina = raiz.find(f"{A}Layout/{A}Page")
    lineas = list(pagina.iter(f"{A}TextLine"))
    textos = {" ".join(s.get("CONTENT") for s in linea.findall(f"{A}String"))
              for linea in lineas}
    assert textos == {"Contrato No. 202600000926", "ACTA DE INICIO"}
    for s in pagina.iter(f"{A}String"):
        wc = float(s.get("WC"))
        assert 0.0 <= wc <= 1.0
        assert re.fullmatch(r"[01]\.\d{2}", s.get("WC"))   # dos decimales


def test_alto_pagina_nativa_sin_posiciones():
    """El esquema permite String sin HPOS/VPOS: las nativas conservan la
    estructura línea a línea sin geometría inventada."""
    raiz = ET.fromstring(alto(_doc_basico()))
    nativa = raiz.findall(f"{A}Layout/{A}Page")[1]
    strings = list(nativa.iter(f"{A}String"))
    assert [s.get("CONTENT") for s in strings] == [
        "Cláusula primera: objeto.", "Cláusula segunda: valor."]
    for s in strings:
        assert s.get("HPOS") is None and s.get("WIDTH") is None
        assert s.get("WC") == "1.00"
    for linea in nativa.iter(f"{A}TextLine"):
        assert linea.get("HPOS") is None


def test_alto_bloques_de_la_capa_relacional():
    l1 = hacer_linea("Título", (100, 40, 250, 70), conf=0.99)
    l2 = hacer_linea("Cuerpo", (100, 100, 260, 130), conf=0.97)
    pagina = hacer_pagina([l1, l2])
    pagina.bloques = [[l1], [l2]]                # forma cruda: listas de Linea
    raiz = ET.fromstring(alto(hacer_doc([pagina])))
    bloques = raiz.findall(f"{A}Layout/{A}Page/{A}PrintSpace/{A}TextBlock")
    assert [b.get("ID") for b in bloques] == ["block_1_1", "block_1_2"]
    assert (bloques[0].get("HPOS"), bloques[0].get("VPOS")) == ("100", "40")


def test_alto_documento_vacio_y_pagina_sin_lineas():
    assert ET.fromstring(alto(hacer_doc([]))).find(f"{A}Layout") is not None
    raiz = ET.fromstring(alto(hacer_doc([hacer_pagina([])])))
    pagina = raiz.find(f"{A}Layout/{A}Page")
    assert pagina.find(f"{A}PrintSpace") is not None
    assert not list(pagina.iter(f"{A}TextBlock"))


def test_alto_golden():
    esperado = (DATOS / "golden_alto.xml").read_text(encoding="utf-8")
    assert alto(_doc_golden()) == esperado


# ============================== CLI (PDF nativo, sin ONNX) ==============================

def _pdf_nativo(ruta: Path, textos_por_pagina: list[str]) -> Path:
    """PDF con capa de texto nativa (Helvetica WinAnsi), una página por texto."""
    with pikepdf.new() as doc:
        for texto in textos_por_pagina:
            doc.add_blank_page(page_size=(612, 792))
            pagina = doc.pages[-1]
            fuente = doc.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
                Encoding=pikepdf.Name.WinAnsiEncoding))
            pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
            escapado = (texto.replace("\\", r"\\")
                        .replace("(", r"\(").replace(")", r"\)"))
            pagina.Contents = doc.make_indirect(pikepdf.Stream(
                doc, ("BT /F1 11 Tf 72 700 Td (" + escapado + ") Tj ET")
                .encode("cp1252")))
        doc.save(ruta)
    return ruta


_TEXTO_NATIVO = ("Clausula primera: el contratista entregara los informes "
                 "pactados en el contrato.")


def _args_basicos(tmp_path: Path) -> list[str]:
    return ["--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")]


def test_cli_hocr_a_stdout(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", [_TEXTO_NATIVO])
    assert main(["hocr", str(ruta)] + _args_basicos(tmp_path)) == 0
    salida = capsys.readouterr().out
    raiz = ET.fromstring(salida)                 # XML bien formado por stdout
    assert len(_por_clase(raiz, "ocr_page")) == 1
    assert "contratista" in salida


def test_cli_hocr_a_archivo(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", [_TEXTO_NATIVO])
    destino = tmp_path / "salida.hocr"
    assert main(["hocr", str(ruta), "-o", str(destino)]
                + _args_basicos(tmp_path)) == 0
    consola = capsys.readouterr()
    assert consola.out == ""                     # el dato fue al archivo
    assert "hOCR escrito" in consola.err
    raiz = ET.fromstring(destino.read_text(encoding="utf-8"))
    assert _por_clase(raiz, "ocr_page")


def test_cli_alto_a_stdout_y_archivo(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", [_TEXTO_NATIVO])
    assert main(["alto", str(ruta)] + _args_basicos(tmp_path)) == 0
    raiz = ET.fromstring(capsys.readouterr().out)
    assert raiz.tag == f"{A}alto"

    destino = tmp_path / "salida.xml"
    assert main(["alto", str(ruta), "-o", str(destino)]
                + _args_basicos(tmp_path)) == 0
    assert "ALTO escrito" in capsys.readouterr().err
    contenidos = [s.get("CONTENT") for s in
                  ET.fromstring(destino.read_text(encoding="utf-8"))
                  .iter(f"{A}String")]
    assert any("contratista" in c for c in contenidos)


def test_cli_hocr_jamas_sobrescribe_la_entrada(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", [_TEXTO_NATIVO])
    original = ruta.read_bytes()
    assert main(["hocr", str(ruta), "-o", str(ruta)]
                + _args_basicos(tmp_path)) == 2
    assert "jamás se sobrescribe" in capsys.readouterr().err
    assert ruta.read_bytes() == original


def test_cli_alto_salida_invalida_falla_antes_de_procesar(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", [_TEXTO_NATIVO])
    codigo = main(["alto", str(ruta), "-o", str(tmp_path / "no" / "r.xml")]
                  + _args_basicos(tmp_path))
    assert codigo == 2
    assert "no existe la carpeta" in capsys.readouterr().err
    carpeta = tmp_path / "dir_existente"
    carpeta.mkdir()
    codigo = main(["hocr", str(ruta), "-o", str(carpeta)]
                  + _args_basicos(tmp_path))
    assert codigo == 2
    assert "es una carpeta" in capsys.readouterr().err


def test_cli_ayuda_lista_hocr_y_alto(capsys):
    assert main([]) == 0
    salida = capsys.readouterr().out
    assert "hocr" in salida and "alto" in salida


# ============================== e2e real (slow) ==============================

@pytest.mark.slow
@requiere_modelos
@pytest.mark.skipif(_pdf_real() is None,
                    reason="falta benchmark/humo/resultado.json: corre scripts/humo.py antes")
def test_e2e_hocr_y_alto_pdf_real():
    """El PDF del humo: el hOCR contiene las líneas clave del acta (vía la
    evidencia gitignorada) con cajas válidas dentro de la página, y el ALTO
    del mismo documento es consistente."""
    from legereocr import Legere

    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    documento = ocr.analizar(_pdf_real(), paginas=slice(0, 1))
    salida = hocr(documento)
    raiz = ET.fromstring(salida)

    paginas = _por_clase(raiz, "ocr_page")
    assert len(paginas) == 1
    px0, py0, px1, py1 = _bbox(paginas[0])
    assert (px0, py0) == (0, 0) and px1 > 500 and py1 > 500

    # líneas del hOCR: texto reconstruido desde sus ocrx_word + caja
    lineas = [(_texto_de_linea_hocr(e), _bbox(e))
              for e in _por_clase(raiz, "ocr_line")]
    assert len(lineas) >= 90, f"solo {len(lineas)} ocr_line"

    evidencia = RAIZ / "benchmark" / "humo" / "resultado.json"
    esperadas = [ln["texto"] for ln in
                 json.loads(evidencia.read_text(encoding="utf-8"))
                 .get("primeras_15_lineas", []) if ln["confianza"] >= 0.99]
    assert esperadas, "evidencia del humo sin líneas de alta confianza"
    ausentes = []
    for texto in esperadas:
        cajas = [caja for t, caja in lineas if texto in t]
        if not cajas:
            ausentes.append(texto)
            continue
        x0, y0, x1, y1 = cajas[0]                # caja válida y dentro de página
        assert px0 <= x0 < x1 <= px1 and py0 <= y0 < y1 <= py1, \
            f"caja inválida para línea clave: {(x0, y0, x1, y1)}"
    assert len(ausentes) <= 1, f"faltan líneas del humo: {ausentes!r}"

    # palabras clave sueltas: al menos una palabra larga de las esperadas
    # aparece como ocrx_word individual con su caja
    palabras_hocr = {w.text for w in _por_clase(raiz, "ocrx_word")}
    claves = {p for texto in esperadas for p in texto.split() if len(p) >= 4}
    assert claves & palabras_hocr, "ninguna palabra clave como ocrx_word"
    for w in _por_clase(raiz, "ocrx_word"):
        assert 0 <= int(_propiedades(w)["x_wconf"]) <= 100

    # ALTO del mismo documento: bien formado y con las mismas líneas clave
    raiz_alto = ET.fromstring(alto(documento))
    textos_alto = {" ".join(s.get("CONTENT") for s in tl.findall(f"{A}String"))
                   for tl in raiz_alto.iter(f"{A}TextLine")}
    presentes = [t for t in esperadas
                 if any(t in linea for linea in textos_alto)]
    assert len(presentes) >= len(esperadas) - 1
