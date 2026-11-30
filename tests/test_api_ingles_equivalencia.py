"""La llamada en inglés da resultados idénticos a la española (documentos sintéticos), y el constructor
acepta los dos idiomas sin ambigüedad."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

import legereocr
from legereocr import Legere, to_dict
from legereocr._ingles import claves_a_espanol
from legereocr.perfiles import resolver_dir_modelos

MODELOS = resolver_dir_modelos()      # respeta LEGERE_MODELOS (worktrees)
_NECESARIOS = ("ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx",
               "ch_PP-LCNet_x0_25_textline_ori.onnx", "PP-LCNet_x1_0_doc_ori.onnx",
               "rec_latin_charset.txt")
requiere_modelos = pytest.mark.skipif(
    not all((MODELOS / n).exists() for n in _NECESARIOS), reason="faltan modelos")


def _fuente(tam: int):
    try:
        return ImageFont.truetype("arial.ttf", tam)
    except OSError:
        return ImageFont.load_default(size=tam)


def _imagen(ruta: Path, lineas: list[str], tabla: bool = False) -> Path:
    img = Image.new("RGB", (900, 120 + 60 * len(lineas)), "white")
    dib = ImageDraw.Draw(img)
    for i, texto in enumerate(lineas):
        dib.text((30, 30 + 60 * i), texto, fill="black", font=_fuente(32))
    if tabla:
        for y in range(20, 20 + 60 * len(lineas) + 40, 60):
            dib.line([(20, y), (880, y)], fill="black", width=2)
        for x in (20, 450, 880):
            dib.line([(x, 20), (x, 20 + 60 * len(lineas))], fill="black", width=2)
    img.save(ruta)
    return ruta


@pytest.fixture(scope="module")
def ocr():
    with Legere(profile="balanced", models_dir=MODELOS, workers=1) as motor:
        yield motor


@pytest.fixture(scope="module")
def docs(tmp_path_factory):
    d = tmp_path_factory.mktemp("sinteticos")
    img1 = _imagen(d / "uno.png", ["CONTRATO 202600000926"])
    img2 = _imagen(d / "dos.png", ["ACTA DE INICIO", "Valor total: $25.000.000", "Fecha: 12 de mayo de 2026"])
    img3 = _imagen(d / "tabla.png", ["ITEM      VALOR", "1         $5.000.000", "2         $7.500.000"], tabla=True)
    pdf = d / "dos_paginas.pdf"
    Image.open(img2).convert("RGB").save(pdf, save_all=True,
                                         append_images=[Image.open(img1).convert("RGB")])
    return {"uno": img1, "dos": img2, "tabla": img3, "pdf": pdf, "dir": d}


def _sin_tiempos(obj):
    """asdict sin los tiempos (varían entre corridas)."""
    if isinstance(obj, dict):
        return {k: _sin_tiempos(v) for k, v in obj.items()
                if k not in ("tiempo_ms", "tiempos_ms", "tiempos") and not str(k).startswith("t_") and "ms" not in str(k).split("_")}
    if isinstance(obj, list):
        return [_sin_tiempos(x) for x in obj]
    return obj


def _igual(a, b):
    assert _sin_tiempos(dataclasses.asdict(a)) == _sin_tiempos(dataclasses.asdict(b))


@requiere_modelos
@pytest.mark.parametrize("clave", ["uno", "dos", "tabla", "pdf"])
def test_analyze_igual_a_analizar(ocr, docs, clave):
    es = ocr.analizar(docs[clave], tablas=True)
    en = ocr.analyze(docs[clave], tables=True)
    assert isinstance(en, legereocr.Document)
    _igual(es, en)
    assert [p.lines for p in en.pages] == [p.lineas for p in es.paginas]
    assert ocr.text(docs[clave]) == ocr.texto(docs[clave])


@requiere_modelos
def test_paginas_y_lote_en_ingles(ocr, docs):
    es_pags = list(ocr.iterar(docs["pdf"], paginas=slice(0, 1)))
    en_pags = list(ocr.iter_pages(docs["pdf"], pages=slice(0, 1)))
    assert len(es_pags) == len(en_pags) == 1
    assert _sin_tiempos(dataclasses.asdict(es_pags[0])) == _sin_tiempos(dataclasses.asdict(en_pags[0]))
    rutas = [docs["uno"], docs["dos"]]
    es_lote = ocr.analizar_lote(rutas)
    en_lote = ocr.analyze_batch(rutas)
    assert len(es_lote) == len(en_lote) == 2
    for a, b in zip(es_lote, en_lote):
        assert isinstance(b, legereocr.BatchResult) and a.ok and b.ok
        _igual(a.documento, b.document)
    assert [r.document.path for r in ocr.iter_batch(rutas)] == [str(p) for p in rutas]


@requiere_modelos
def test_salidas_en_ingles_dan_los_mismos_bytes_o_texto(ocr, docs):
    d = docs["dir"]
    ocr.excel(docs["tabla"], d / "es.xlsx")
    ocr.xlsx(path=docs["tabla"], output=d / "en.xlsx")
    ocr.word(docs["dos"], d / "es.docx")
    ocr.docx(path=docs["dos"], output=d / "en.docx")
    assert (d / "es.xlsx").exists() and (d / "en.xlsx").exists()
    assert (d / "es.docx").exists() and (d / "en.docx").exists()
    ocr.pdf_buscable(docs["dos"], d / "es.pdf")
    ocr.searchable_pdf(docs["dos"], d / "en.pdf")
    ocr.pdf_transcrito(docs["dos"], d / "est.pdf")
    ocr.transcribed_pdf(docs["dos"], d / "ent.pdf")
    for n in ("es.pdf", "en.pdf", "est.pdf", "ent.pdf"):
        assert (d / n).read_bytes()[:5] == b"%PDF-"
    seg_es = ocr.segmentos(docs["dos"])
    seg_en = ocr.segments(docs["dos"])
    assert seg_es == seg_en and seg_es
    trad = {s.id: s.texto.upper() for s in seg_es}
    ocr.reinsertar(docs["dos"], trad, d / "r_es.pdf")
    ocr.reinsert(docs["dos"], trad, d / "r_en.pdf")
    assert (d / "r_es.pdf").exists() and (d / "r_en.pdf").exists()


@requiere_modelos
def test_ubicar_comparar_manifiesto_en_ingles(ocr, docs):
    doc = ocr.analizar(docs["dos"])
    assert Legere.ubicar(doc, "ACTA DE INICIO") == Legere.locate(doc, "ACTA DE INICIO")
    assert (Legere.ubicar_lote(doc, {"a": "ACTA DE INICIO"})
            == Legere.locate_batch(doc, {"a": "ACTA DE INICIO"}))
    def sin_tiempo(x):
        return re.sub(r"tiempo_ms=[0-9.e-]+", "", repr(x))

    assert (sin_tiempo(ocr.comparar(docs["dos"], docs["dos"]))
            == sin_tiempo(ocr.compare(docs["dos"], docs["dos"])))
    d = docs["dir"]
    (d / "m_es.json").unlink(missing_ok=True)
    ocr.manifiesto(docs["dos"], [d / "es.pdf"], d / "m_es.json")
    ocr.manifest(docs["dos"], [d / "es.pdf"], d / "m_en.json")
    assert (d / "m_es.json").exists() and (d / "m_en.json").exists()
    assert (sin_tiempo(ocr.partir_lote(docs["pdf"])) == sin_tiempo(ocr.split_batch(docs["pdf"])))
    mejoradas_es = Legere.mejorar(docs["dos"])
    mejoradas_en = Legere.enhance(docs["dos"])
    assert len(mejoradas_es) == len(mejoradas_en)


def test_anonymize_en_ingles_delega(monkeypatch):
    llamado = {}

    def falso(self, ruta, salida=None, **kw):
        llamado.update(ruta=ruta, salida=salida, **kw)
        return "ok"

    monkeypatch.setattr(legereocr.api._LegereNucleo, "anonimizar", falso)
    motor = Legere.__new__(Legere)
    assert motor.anonymize("a.pdf", "b.pdf", values=["x"], anchors=[1], boxes=[2], detectors=[3],
                           require_verification=False, mode="faithful", extra=1) == "ok"
    assert llamado == dict(ruta="a.pdf", salida="b.pdf", valores=["x"], anclajes=[1], cajas=[2], detectores=[3],
                           modo="fiel", mrc_lite=False, pdfa=False, documento=None, password=None,
                           hotwords=None, reocr=True, exigir_verificacion=False, extra=1)


# ----------------------------------------------------------------------------- constructor (sin modelos)

def test_constructor_perfiles_en_ingles():
    for en, es in (("light", "minimo"), ("balanced", "equilibrado"), ("accurate", "maximo")):
        with Legere(profile=en, models_dir=MODELOS) as a, Legere(perfil=es, modelos_dir=MODELOS) as b:
            assert a.perfil.nombre == b.perfil.nombre == es
            assert a.profile.nombre == es
        with Legere(en, MODELOS) as c:                # posicional: el valor inglés también vale
            assert c.perfil.nombre == es
    with Legere(profile="auto", models_dir=MODELOS) as auto:
        assert auto.perfil.nombre in ("minimo", "equilibrado")


def test_constructor_kwargs_en_ingles_equivalen():
    with Legere(profile="balanced", lang="es", models_dir=MODELOS, workers=1, det_side_limit=800,
                confidence_threshold=0.6, barcodes=False, stamps=True) as en, \
         Legere(perfil="equilibrado", idioma="es", modelos_dir=MODELOS, workers=1, det_limite_lado=800,
                umbral_confianza=0.6, codigos=False, sellos=True) as es:
        assert en.perfil == es.perfil
        assert en.lang == en.idioma == "es"
        assert en._sellos is True and es._sellos is True
        assert en.domain is None and en.dominio is None


def test_constructor_dominio_en_ingles():
    with Legere(profile="balanced", models_dir=MODELOS, domain="es-legal") as motor:
        assert motor.domain == motor.dominio == "es-legal"


@pytest.mark.parametrize("kwargs", [
    {"perfil": "maximo", "profile": "light"},
    {"modelos_dir": "a", "models_dir": "b"},
    {"idioma": "es", "lang": "es"},
    {"dominio": "es-legal", "domain": "es-legal"},
    {"sellos": True, "stamps": True},
    {"rotulos_firma": ["x"], "signature_labels": ["x"]},
    {"det_limite_lado": 800, "det_side_limit": 800},
])
def test_constructor_dos_nombres_del_mismo_parametro_es_typeerror(kwargs):
    with pytest.raises(TypeError, match="dos veces|twice|dos nombres"):
        Legere(**kwargs)


def test_word_excel_dos_nombres_typeerror():
    motor = Legere.__new__(Legere)
    with pytest.raises(TypeError):
        motor.docx("a.pdf", "b.docx", path="a.pdf")
    with pytest.raises(TypeError):
        motor.xlsx(output="x.xlsx")


def test_overrides_desconocido_sigue_dando_typeerror():
    with pytest.raises(TypeError, match="override desconocido"):
        Legere(models_dir=MODELOS, no_existe=1)


# ----------------------------------------------------------------------------- JSON con claves en inglés

def test_to_dict_es_identico_a_asdict_y_en_es_biyectivo():
    from tests.test_api_ingles_tipos import _documento, _tabla
    doc = _documento()
    assert to_dict(doc) == dataclasses.asdict(doc)
    assert to_dict(doc, keys="es") == dataclasses.asdict(doc)
    en = to_dict(doc, keys="en")
    assert list(en) == ["pages", "path", "pipeline_version", "diagnostics"]
    pagina = en["pages"][0]
    assert pagina["lines"][0]["words"][0]["text"] == "CONTRATO"
    assert pagina["blocks"][0]["kind"] == "titulo" and pagina["fields"][0]["value"] == "202600000926"
    assert pagina["transform"]["rotation"] == 90 and pagina["diagnostics"] == {"clave": 1}
    assert claves_a_espanol(en) == dataclasses.asdict(doc)
    t = to_dict(_tabla(), keys="en")
    assert t["records"] == [{"VALOR": "1"}]            # los encabezados de tabla son DATOS: no se traducen
    assert claves_a_espanol(t, "Tabla") == dataclasses.asdict(_tabla())
    with pytest.raises(ValueError):
        to_dict(doc, keys="fr")


def _claves_estructura(obj, vistas: set):
    """Pares (clase, campo) que recorre asdict sobre ``obj`` (solo claves de dataclass)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            vistas.add((type(obj).__name__, f.name))
            _claves_estructura(getattr(obj, f.name), vistas)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            _claves_estructura(x, vistas)
    elif isinstance(obj, dict):
        for x in obj.values():
            _claves_estructura(x, vistas)


@requiere_modelos
def test_to_dict_cubre_toda_clave_de_documentos_reales_de_prueba(ocr, docs):
    from legereocr import _ingles as T
    vistas: set = set()
    for clave in ("uno", "dos", "tabla", "pdf"):
        doc = ocr.analizar(docs[clave], tablas=True)
        assert claves_a_espanol(to_dict(doc, keys="en")) == to_dict(doc)
        _claves_estructura(doc, vistas)
    assert vistas
    for clase, campo in vistas:
        assert campo in T.CAMPOS.get(clase, {}) or campo in T.SIN_CAMBIO.get(clase, ()), (clase, campo)
