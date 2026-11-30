"""Gancho de traducción: segmentos, reinserción, ida y vuelta con identidad y casos hostiles.

Todo sintético y sin modelos: el ``Documento`` se arma a mano (líneas con palabras, capa relacional y una tabla
del nivel 3). El contrato de contrato en los textos es siempre ``202600000926``.
"""
from __future__ import annotations

import copy
import json
import zipfile

import pikepdf
import pytest

from legereocr import relaciones
from legereocr.salidas import (estructura, hocr, alto, markdown, pdf_transcrito, reinsertar,
                               segmentos_traducibles, verificar_traduccion)
from legereocr.salidas.traduccion import tramos_no_traducir
from legereocr.tablas import Celda, Tabla
from legereocr.tablas.estructura import CeldaEstructura
from legereocr.tablas.registros import construir_registros, nombres_de_columnas
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _linea(texto, x0, y0, x1, y1, conf=0.97):
    palabras, cursor, total = [], 0, max(1, len(texto))
    for w in texto.split():
        a = x0 + (x1 - x0) * texto.index(w, cursor) / total
        b = a + (x1 - x0) * len(w) / total
        palabras.append(Palabra(w, (a, y0, b, y1), conf))
        cursor = texto.index(w, cursor) + len(w)
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=conf, palabras=palabras)


def _tabla(filas, x0, y0, ancho_col, alto_fila):
    """Tabla del nivel 3 con ``filas`` (lista de listas de texto) y las líneas que caen dentro de cada celda."""
    celdas, lineas = [], []
    for r, fila in enumerate(filas):
        for c, texto in enumerate(fila):
            caja = (x0 + c * ancho_col, y0 + r * alto_fila, x0 + (c + 1) * ancho_col, y0 + (r + 1) * alto_fila)
            celdas.append(Celda(fila=r, columna=c, rowspan=1, colspan=1, caja=caja, texto=texto, confianza=0.9,
                                conf_estructura=0.95, conf_ocr=0.9, es_encabezado=r == 0))
            lineas.append(_linea(texto, caja[0] + 6, caja[1] + 8, caja[2] - 6, caja[3] - 8))
    rej = [CeldaEstructura(c.fila, c.columna, 1, 1, c.caja, c.conf_estructura, c.es_encabezado) for c in celdas]
    textos = [c.texto for c in celdas]
    enc, filas_enc = nombres_de_columnas(rej, textos, len(filas[0]))
    regs = construir_registros(rej, textos, [c.confianza for c in celdas], enc, filas_enc, len(filas))
    tabla = Tabla(region=(x0, y0, x0 + ancho_col * len(filas[0]), y0 + alto_fila * len(filas)), confianza_region=0.9,
                  n_filas=len(filas), n_columnas=len(filas[0]), celdas=celdas, encabezados=enc, registros=regs)
    return tabla, lineas


def _doc(con_tabla=True, con_relaciones=True):
    lineas = [
        _linea("INFORME GENERAL DEL PROYECTO", 300, 60, 800, 110),
        _linea("Este documento describe el contrato 202600000926 firmado", 100, 200, 900, 232),
        _linea("el 21/10/2026 por un valor de $5.000.000 entre las partes", 100, 240, 900, 272),
        _linea("y se puede consultar en https://ejemplo.test/doc o escribir a area@ejemplo.test", 100, 280, 900, 312),
        _linea("• primer punto del listado de cosas", 100, 400, 700, 430),
        _linea("• segundo punto del listado", 100, 440, 600, 470),
        _linea("Pagina 1 de 3", 400, 1130, 600, 1160),
    ]
    tablas = []
    if con_tabla:
        tabla, lt = _tabla([["Concepto", "Valor"], ["Servicio mensual", "$1.200.000"], ["Codigo AB-1234", "30%"]],
                           100, 600, 300, 60)
        tablas = [tabla]
        lineas += lt
    pagina = Pagina(indice=0, ancho=1000, alto=1200, lineas=lineas, transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 150.0})
    if con_relaciones:
        relaciones.extraer_pagina(pagina)
    if tablas:
        pagina.tablas = tablas
    return Documento(paginas=[pagina], ruta="sintetico.pdf", version_pipeline="test")


def _identidad(doc):
    return {s.id: s.texto for s in segmentos_traducibles(doc)}


def _salidas(doc, tmp_path, nombre):
    """Texto de todas las salidas que no necesitan imagen, más el PDF transcrito (contenido de página)."""
    pdf = tmp_path / f"{nombre}.pdf"
    pdf_transcrito(doc, pdf)
    with pikepdf.open(pdf) as p:
        contenido = p.pages[0].Contents.read_bytes()
    return {"markdown": markdown(doc), "estructura": json.dumps(estructura(doc), sort_keys=True, default=str),
            "hocr": hocr(doc), "alto": alto(doc), "pdf": contenido}


# ------------------------------- segmentos -------------------------------

def test_segmentos_tipos_ids_y_orden():
    segs = segmentos_traducibles(_doc())
    ids = [s.id for s in segs]
    assert len(ids) == len(set(ids))
    assert segs[0].tipo == "titulo" and segs[0].texto == "INFORME GENERAL DEL PROYECTO"
    tipos = {s.tipo for s in segs}
    assert {"titulo", "parrafo", "lista", "celda"} <= tipos
    celdas = [s for s in segs if s.tipo == "celda"]
    assert len(celdas) == 6 and celdas[0].id == "p0.t0.f0c0" and celdas[1].columna == 1 and celdas[0].es_encabezado
    assert [s.texto for s in celdas][:2] == ["Concepto", "Valor"]
    assert any(s.tipo == "pie" and "Pagina 1" in s.texto for s in segs)
    assert all(len(s.caja) == 4 for s in segs)


def test_ids_estables_entre_corridas_y_no_muta():
    doc = _doc()
    antes = copy.deepcopy(doc)
    assert [s.id for s in segmentos_traducibles(doc)] == [s.id for s in segmentos_traducibles(_doc())]
    assert doc == antes


def test_celdas_no_se_duplican_como_bloque():
    textos = [s.texto for s in segmentos_traducibles(_doc())]
    assert textos.count("Servicio mensual") == 1 and textos.count("$1.200.000") == 1


def test_sin_capa_relacional_tambien_segmenta():
    segs = segmentos_traducibles(_doc(con_tabla=False, con_relaciones=False))
    assert any("contrato 202600000926" in s.texto for s in segs)


def test_no_traducir_marca_numeros_importes_fechas_codigos_correos_urls():
    por_clase = {}
    for seg in segmentos_traducibles(_doc()):
        for t in seg.no_traducir:
            assert seg.texto[t.inicio:t.fin] == t.texto
            por_clase.setdefault(t.clase, set()).add(t.texto)
    assert "202600000926" in por_clase["numero"]
    assert "$5.000.000" in por_clase["importe"] and "30%" in por_clase["importe"]
    assert "21/10/2026" in por_clase["fecha"]
    assert "AB-1234" in por_clase["codigo"]
    assert "area@ejemplo.test" in por_clase["correo"]
    assert "https://ejemplo.test/doc" in por_clase["url"]


def test_tramos_sin_solapes_y_sin_falsos_positivos():
    assert tramos_no_traducir("hola mundo, esto es 2do intento en 3D") == []
    tr = tramos_no_traducir("Ver www.ejemplo.test/a1. Luego 12,5 y AB-12.")
    assert [t.texto for t in tr] == ["www.ejemplo.test/a1", "12,5", "AB-12"]


# ------------------------------- ida y vuelta -------------------------------

@pytest.mark.parametrize("con_tabla", [True, False])
@pytest.mark.parametrize("con_relaciones", [True, False])
def test_identidad_cero_diferencias_en_todas_las_salidas(tmp_path, con_tabla, con_relaciones):
    doc = _doc(con_tabla, con_relaciones)
    nuevo = reinsertar(doc, _identidad(doc))
    a, b = _salidas(doc, tmp_path, "a"), _salidas(nuevo, tmp_path, "b")
    for clave in a:
        assert a[clave] == b[clave], clave
    informe = nuevo.diagnostico["traduccion"]
    assert informe["reinsertados"] == 0 and informe["avisos"] == []


def test_identidad_word_igual(tmp_path):
    pytest.importorskip("docx")
    from legereocr.salidas import documento_a_word

    doc = _doc()
    nuevo = reinsertar(doc, _identidad(doc))
    documento_a_word(doc, tmp_path / "a.docx")
    documento_a_word(nuevo, tmp_path / "b.docx")
    xml = [zipfile.ZipFile(tmp_path / n).read("word/document.xml") for n in ("a.docx", "b.docx")]
    assert xml[0] == xml[1]


def test_reinsertar_no_muta_el_original():
    doc = _doc()
    antes = copy.deepcopy(doc)
    reinsertar(doc, {s.id: s.texto.upper() for s in segmentos_traducibles(doc)})
    assert doc == antes
    assert getattr(doc.paginas[0].lineas[0], "traducida", False) is False


def test_sin_gancho_no_hay_marcas_ni_diagnostico():
    doc = _doc()
    assert "traduccion" not in doc.diagnostico
    assert not any(getattr(l, "traducida", False) for l in doc.paginas[0].lineas)


# ------------------------------- traducciones simuladas -------------------------------

def test_mayusculas_reinserta_todo_y_avisa_el_codigo(tmp_path):
    doc = _doc()
    trad = {s.id: s.texto.upper() for s in segmentos_traducibles(doc)}
    nuevo = reinsertar(doc, trad)
    informe = nuevo.diagnostico["traduccion"]
    assert informe["reinsertados"] > 0 and informe["segmentos"] == len(trad)
    md = markdown(nuevo)
    assert "ESTE DOCUMENTO DESCRIBE EL CONTRATO 202600000926 FIRMADO" in md.replace("\n", " ")
    avisados = {a["id"] for a in informe["avisos"] if a["tipo"] == "no_traducir_alterado"}
    celda_codigo = next(s.id for s in segmentos_traducibles(doc) if s.texto == "Codigo AB-1234")
    assert celda_codigo not in avisados          # AB-1234 ya era mayuscula: el tramo protegido no cambio
    parrafo_url = next(s.id for s in segmentos_traducibles(doc) if "https://" in s.texto)
    assert parrafo_url in avisados               # la URL y el correo en minuscula si cambiaron


def test_alargar_30_por_ciento_no_pierde_segmentos_y_encoge_la_letra(tmp_path):
    doc = _doc()
    segs = segmentos_traducibles(doc)
    trad = {s.id: s.texto + " " + " ".join(["extra"] * max(1, len(s.texto) // 24)) for s in segs}
    nuevo = reinsertar(doc, trad)
    assert nuevo.diagnostico["traduccion"]["reinsertados"] == len(segs)
    segs2 = {s.id: s.texto for s in segmentos_traducibles(nuevo)}
    assert set(segs2) == {s.id for s in segs}
    for ident, texto in trad.items():
        assert " ".join(segs2[ident].split()) == " ".join(texto.split()), ident
    pdf = tmp_path / "largo.pdf"
    pdf_transcrito(nuevo, pdf)
    base = tmp_path / "base.pdf"
    pdf_transcrito(doc, base)

    def tamanos(ruta):
        with pikepdf.open(ruta) as p:
            import re
            return [float(m) for m in re.findall(rb"/F\d+ ([\d.]+) Tf", p.pages[0].Contents.read_bytes())]
    assert min(tamanos(pdf)) < min(tamanos(base))       # se redujo la letra
    import pypdfium2 as pdfium
    texto = pdfium.PdfDocument(str(pdf))[0].get_textpage().get_text_bounded()
    assert "extra" in texto


def test_traduccion_mas_corta_y_vacia_no_rompe(tmp_path):
    doc = _doc()
    segs = segmentos_traducibles(doc)
    parrafo = next(s for s in segs if s.tipo == "parrafo")
    nuevo = reinsertar(doc, {parrafo.id: "Corto.", segs[0].id: ""})
    md = markdown(nuevo)
    assert "Corto." in md and "INFORME GENERAL" not in md
    pdf_transcrito(nuevo, tmp_path / "x.pdf")
    assert hocr(nuevo) and alto(nuevo)


def test_reparto_conserva_palabras_y_cajas_dentro_de_la_linea():
    doc = _doc(con_tabla=False)
    parrafo = next(s for s in segmentos_traducibles(doc) if s.tipo == "parrafo")
    texto = "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciseis"
    nuevo = reinsertar(doc, {parrafo.id: texto})
    lineas = [l for l in nuevo.paginas[0].lineas if l.texto and getattr(l, "traducida", False)]
    assert " ".join(l.texto for l in lineas).split() == texto.split()
    for l in lineas:
        assert [p.texto for p in l.palabras] == l.texto.split()
        assert all(l.caja[0] - 1e-6 <= p.caja[0] and p.caja[2] <= l.caja[2] + 1e-6 for p in l.palabras)


def test_titulo_multirenglon_respeta_saltos():
    from legereocr.tipos import Bloque

    l1, l2 = _linea("PRIMERA PARTE DEL TITULO", 250, 60, 750, 110), _linea("SEGUNDA PARTE", 350, 120, 650, 170)
    pag = Pagina(indice=0, ancho=1000, alto=1200, transformacion=Transformacion(), diagnostico={"dpi_efectivo": 150.0},
                 lineas=[l1, l2], bloques=[Bloque("titulo", (250, 60, 750, 170), [l1, l2])])
    doc = Documento(paginas=[pag], ruta="s.pdf", version_pipeline="t")
    titulo = segmentos_traducibles(doc)[0]
    assert titulo.tipo == "titulo" and titulo.texto == "PRIMERA PARTE DEL TITULO\nSEGUNDA PARTE"
    nuevo = reinsertar(doc, {titulo.id: "FIRST PART\nSECOND"})
    assert [l.texto for l in nuevo.paginas[0].lineas] == ["FIRST PART", "SECOND"]


def test_tabla_encabezados_y_registros_se_reconstruyen():
    doc = _doc()
    trad = {"p0.t0.f0c0": "Item", "p0.t0.f0c1": "Amount", "p0.t0.f1c0": "Monthly service"}
    nuevo = reinsertar(doc, trad)
    tabla = nuevo.paginas[0].tablas[0]
    assert tabla.encabezados == ["Item", "Amount"]
    assert tabla.registros[0]["Item"] == "Monthly service" and tabla.registros[0]["Amount"] == "$1.200.000"
    assert "| Item | Amount |" in tabla.markdown()
    assert doc.paginas[0].tablas[0].encabezados == ["Concepto", "Valor"]
    est = estructura(nuevo)["paginas"][0]["tablas"][0]
    assert est["encabezados"] == ["Item", "Amount"]


def test_avisos_id_desconocido_y_verificacion_previa():
    doc = _doc()
    segs = segmentos_traducibles(doc)
    celda = next(s for s in segs if s.texto == "$1.200.000")
    avisos = verificar_traduccion(doc, {celda.id: "$1,200,000", "p9.b9": "x"})
    tipos = {(a.id, a.tipo) for a in avisos}
    assert (celda.id, "no_traducir_alterado") in tipos and ("p9.b9", "id_desconocido") in tipos
    assert verificar_traduccion(doc, {celda.id: "USD amount $1.200.000"}) == []
    nuevo = reinsertar(doc, {"p9.b9": "x"})
    assert nuevo.diagnostico["traduccion"]["reinsertados"] == 0


def test_alfabeto_que_el_pdf_no_dibuja_avisa():
    doc = _doc()
    seg = segmentos_traducibles(doc)[0]
    avisos = verificar_traduccion(doc, {seg.id: "项目总报告"})
    assert [a.tipo for a in avisos] == ["pdf_no_representable"]


def test_entradas_invalidas():
    doc = _doc()
    with pytest.raises(TypeError):
        reinsertar(doc, ["no", "dict"])
    with pytest.raises(TypeError):
        reinsertar(doc, {"p0.b0": 5})
    with pytest.raises(ValueError):
        reinsertar(doc, {"p0.b0": "x" * 100_001})


def test_campos_se_redetectan_en_pagina_tocada():
    pag = Pagina(indice=0, ancho=1000, alto=1200, transformacion=Transformacion(), diagnostico={"dpi_efectivo": 150.0},
                 lineas=[_linea("Codigo:", 100, 200, 220, 230), _linea("XY-77", 400, 202, 520, 232),
                         _linea("Serie:", 100, 250, 210, 280), _linea("202600000926", 400, 252, 640, 282)])
    relaciones.extraer_pagina(pag)
    doc = Documento(paginas=[pag], ruta="s.pdf", version_pipeline="t")
    idc = next(s.id for s in segmentos_traducibles(doc) if s.texto.startswith("Codigo"))
    nuevo = reinsertar(doc, {idc: "Code: XY-77"})
    assert "**Code:** XY-77" in markdown(nuevo)


# ------------------------------- API y CLI sobre un PDF nativo (sin modelos) -------------------------------

def _pdf_nativo(ruta, texto):
    with pikepdf.new() as pdf:
        pdf.add_blank_page(page_size=(612, 792))
        pagina = pdf.pages[-1]
        fuente = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                      BaseFont=pikepdf.Name.Helvetica, Encoding=pikepdf.Name.WinAnsiEncoding))
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
        pagina.Contents = pdf.make_indirect(pikepdf.Stream(pdf, ("BT /F1 11 Tf 72 700 Td (" + texto + ") Tj ET").encode("cp1252")))
        pdf.save(ruta)
    return ruta


def test_cli_segmentos_y_reinsertar(tmp_path, capsys):
    from legereocr.cli import main

    ruta = _pdf_nativo(tmp_path / "n.pdf", "El contrato 202600000926 vence el 21/10/2026 sin demora alguna.")
    base = ["--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")]
    seg_json = tmp_path / "seg.json"
    assert main(["segmentos", str(ruta), "--json", str(seg_json)] + base) == 0
    segs = json.loads(seg_json.read_text(encoding="utf-8"))
    assert segs and any(t["texto"] == "202600000926" for s in segs for t in s["no_traducir"])
    trad = {s["id"]: s["texto"].replace("El contrato", "The contract").replace("vence el", "expires on")
            .replace("sin demora alguna", "without delay") for s in segs}
    (tmp_path / "t.json").write_text(json.dumps(trad), encoding="utf-8")
    for ext in ("md", "json", "pdf"):
        assert main(["reinsertar", str(ruta), str(tmp_path / "t.json"), "-o", str(tmp_path / f"o.{ext}")] + base) == 0
    assert "The contract 202600000926 expires on 21/10/2026 without delay" in (tmp_path / "o.md").read_text(encoding="utf-8")
    assert "expires on" in (tmp_path / "o.json").read_text(encoding="utf-8")
    import pypdfium2 as pdfium
    assert "without delay" in pdfium.PdfDocument(str(tmp_path / "o.pdf"))[0].get_textpage().get_text_bounded()
    err = capsys.readouterr().err
    assert "no_traducir_alterado" not in err
    assert main(["reinsertar", str(ruta), str(tmp_path / "t.json"), "-o", str(tmp_path / "o.txt")] + base) == 2
    assert main(["reinsertar", str(ruta), str(tmp_path / "t.json"), "-o", str(ruta)] + base) == 2


def test_cli_reinsertar_rechaza_ids_repetidos_o_no_texto(tmp_path):
    from legereocr.cli import main

    ruta = _pdf_nativo(tmp_path / "n.pdf", "El contrato 202600000926 vence el 21/10/2026 sin demora alguna.")
    base = ["--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")]
    casos = {"dup.json": '{"p0.b0": "a", "p0.b0": "b"}',
             "lista_dup.json": '[{"id": "p0.b0", "texto": "a"}, {"id": "p0.b0", "texto": "b"}]',
             "lista_id_lista.json": '[{"id": ["p0.b0"], "texto": "a"}]'}
    for nombre, contenido in casos.items():
        (tmp_path / nombre).write_text(contenido, encoding="utf-8")
        assert main(["reinsertar", str(ruta), str(tmp_path / nombre), "-o", str(tmp_path / "o.md")] + base) == 2, nombre
        assert not (tmp_path / "o.md").exists()


def _linea_proporcional(texto, x0, y0, tam=40.0, conf=0.97):
    """Línea cuyas palabras miden lo que Helvetica da a ``tam`` px (letra proporcional, NO monoespaciada)."""
    from legereocr.salidas.pdf_transcrito import _ancho_milesimas

    palabras, x = [], float(x0)
    for w in texto.split():
        ancho = _ancho_milesimas(w, False) / 1000.0 * tam
        palabras.append(Palabra(w, (x, y0, x + ancho, y0 + tam), conf))
        x += ancho + 0.278 * tam
    return Linea(texto=texto, caja=(float(x0), float(y0), x - 0.278 * tam, y0 + tam), confianza=conf, palabras=palabras)


def test_pagina_traducida_no_se_vuelve_mono_ni_se_estira(tmp_path):
    """El reparto de la traducción es proporcional al nº de letras: medido como original parecería Courier y el texto se
    estiraba a la caja. La tipografía y el tamaño salen de lo ORIGINAL y la traducción va a su ancho natural (Tz 100)."""
    import re

    from legereocr.salidas.maqueta import _es_monoespaciada_por_cajas

    originales = ["Fecha de suscripcion del contrato marco", "Valor total del contrato en pesos colombianos",
                  "Plazo de ejecucion previsto para la obra", "Supervisor designado por la entidad contratante",
                  "Objeto del contrato de prestacion de servicios", "Contratista seleccionado en el proceso abierto",
                  "Modalidad de seleccion de la contratacion directa", "Numero del contrato 202600000926 vigente hoy"]
    lineas = [_linea_proporcional(t, 100, 100 + 70 * i) for i, t in enumerate(originales)]
    pag = Pagina(indice=0, ancho=1200, alto=800, transformacion=Transformacion(), diagnostico={"dpi_efectivo": 150.0},
                 lineas=lineas)
    doc = Documento(paginas=[pag], ruta="s.pdf", version_pipeline="t")
    assert not _es_monoespaciada_por_cajas(pag)
    traducciones = {s.id: t for s, t in zip(segmentos_traducibles(doc), [
        "Date of signing the framework contract", "Total contract value in Colombian pesos",
        "Planned execution term for the work", "Supervisor appointed by the contracting entity",
        "Purpose of the services contract", "Contractor selected in the open process",
        "Selection method for direct contracting", "Contract number 202600000926 in force today"])}
    nuevo = reinsertar(doc, traducciones)
    assert any(getattr(l, "traducida", False) for l in nuevo.paginas[0].lineas)
    assert not _es_monoespaciada_por_cajas(nuevo.paginas[0])
    salida = tmp_path / "t.pdf"
    pdf_transcrito(nuevo, salida)
    with pikepdf.open(salida) as pdf:
        crudo = pdf.pages[0].Contents
        contenido = b"".join(s.read_bytes() for s in (crudo if isinstance(crudo, pikepdf.Array) else [crudo]))
        fuentes = {str(n).lstrip("/"): str(f.get("/BaseFont")) for n, f in pdf.pages[0].Resources.Font.items()}
    usadas = {fuentes[n.decode()] for n in re.findall(rb"/(\w+) [\d.]+ Tf", contenido)}
    assert not any("Courier" in u for u in usadas), usadas
    tz = [float(t) for t in re.findall(rb"([\d.]+) Tz", contenido)]
    assert tz and all(abs(t - 100.0) < 0.06 for t in tz), tz
