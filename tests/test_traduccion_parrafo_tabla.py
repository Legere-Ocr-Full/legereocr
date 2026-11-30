"""Párrafo partido por renglones en filas de ancho completo de una tabla (acta torcida) y salvaguarda de contenido."""
from __future__ import annotations

from legereocr.salidas.traduccion import reinsertar, segmentos_traducibles
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion
from legereocr.traduccion.perdida import contenido_perdido
from legereocr.traduccion.traductor import Traductor

RENGLONES = ["En la ciudad de Villa Ejemplo, a los quince (15) dias del mes de marzo",
             "de 2026, las partes convienen comenzar la ejecucion del contrato de",
             "conocer las obligaciones contractuales y el cronograma aprobado."]


def _linea(texto, x0, y0, x1, y1):
    n, total, cursor, pal = max(1, len(texto)), max(1, len(texto)), 0, []
    for w in texto.split():
        i = texto.index(w, cursor)
        pal.append(Palabra(w, (x0 + (x1 - x0) * i / n, y0, x0 + (x1 - x0) * (i + len(w)) / n, y1), 0.97))
        cursor = i + len(w)
    return Linea(texto=texto, caja=(float(x0), float(y0), float(x1), float(y1)), confianza=0.97, palabras=pal)


def _doc_torcido():
    celdas, lineas = [], []

    def celda(f, c, colspan, caja, texto, enc=False):
        celdas.append(Celda(fila=f, columna=c, rowspan=1, colspan=colspan, caja=caja, texto=texto, confianza=0.9,
                            conf_estructura=0.9, conf_ocr=0.9, es_encabezado=enc))
        lineas.append(_linea(texto, caja[0] + 5, caja[1] + 5, caja[2] - 5, caja[3] - 5))

    celda(0, 0, 2, (0, 0, 1000, 60), "ACTA DE INICIO", True)
    celda(1, 0, 1, (0, 60, 400, 120), "Contratista:")
    celda(1, 1, 1, (400, 60, 1000, 120), "Distribuidora Ejemplo")
    for i, texto in enumerate(RENGLONES):
        celda(2 + i, 0, 2, (0, 120 + 60 * i, 1000, 180 + 60 * i), texto)
    tabla = Tabla(region=(0, 0, 1000, 300), confianza_region=0.9, n_filas=5, n_columnas=2, celdas=celdas,
                  encabezados=[], registros=[])
    pagina = Pagina(indice=0, ancho=1000, alto=1200, lineas=lineas, transformacion=Transformacion(),
                    diagnostico={"dpi_efectivo": 150.0})
    pagina.tablas = [tabla]
    return Documento(paginas=[pagina], ruta="sintetico.pdf", version_pipeline="test")


def test_filas_de_ancho_completo_forman_un_solo_segmento():
    segs = segmentos_traducibles(_doc_torcido())
    parrafos = [s for s in segs if "marzo" in s.texto]
    assert len(parrafos) == 1
    assert parrafos[0].texto.split("\n") == RENGLONES
    assert not any(s.texto in RENGLONES for s in segs)
    # el título (una sola fila de ancho completo) y los pares clave-valor siguen por celda
    assert {"ACTA DE INICIO", "Contratista:", "Distribuidora Ejemplo"} <= {s.texto for s in segs}


def test_reinsercion_del_parrafo_unido_reparte_entre_sus_renglones_y_celdas():
    doc = _doc_torcido()
    seg = next(s for s in segmentos_traducibles(doc) if "marzo" in s.texto)
    nuevo = reinsertar(doc, {seg.id: "In the city of Villa Ejemplo, on the fifteenth (15) day of the month of March "
                                     "of 2026, the parties agree to begin the execution of the contract"})
    celdas = [c for c in nuevo.paginas[0].tablas[0].celdas if c.fila >= 2]
    assert all(c.texto.strip() for c in celdas)
    todo = " ".join(c.texto for c in celdas).split()
    assert " ".join(todo).endswith("the contract") and "March" in todo
    lineas = [l.texto for l in nuevo.paginas[0].lineas if l.texto]
    assert any("March" in t for t in lineas)
    assert nuevo.diagnostico["traduccion"]["avisos"] == []


def test_identidad_del_parrafo_unido_no_cambia_nada():
    doc = _doc_torcido()
    nuevo = reinsertar(doc, {s.id: s.texto for s in segmentos_traducibles(doc)})
    assert [c.texto for c in nuevo.paginas[0].tablas[0].celdas] == [c.texto for c in doc.paginas[0].tablas[0].celdas]


def test_contenido_perdido_detecta_el_mes_y_el_numero_en_letra():
    fuente = "a los quince (15) días del mes de marzo de 2026"
    assert contenido_perdido(fuente, "on the fifteenth (15) days of the of 2026") == ["marzo"]
    assert contenido_perdido(fuente, "on the fifteenth (15) days of the month of March of 2026") == []
    assert contenido_perdido("Firmado el diez de mayo", "Signed on May tenth") == []
    assert contenido_perdido("Firmado el diez de mayo", "Signed on the tenth") == ["mayo"]
    assert contenido_perdido("Pagó treinta pesos", "He paid thirty pesos") == []
    assert contenido_perdido("el contrato", "the contract") == []          # sin léxico: nada que verificar


def test_contenido_perdido_banda_de_longitud():
    fuente = "las partes convienen comenzar la ejecución del contrato de obra"
    assert contenido_perdido(fuente, "contract") == ["longitud"]
    assert contenido_perdido(fuente, "the parties agree to start executing the construction contract") == []


def test_trozo_prefiere_la_hipotesis_sin_perdida_y_anota_si_ninguna_la_tiene():
    t = object.__new__(Traductor)
    t.origen, t.destino, t._alertas = "es", "en", []
    t._tramos_inseguros = lambda texto, mayus=False: []
    fuente = "firmado el quince de marzo de 2026"
    t._candidatos = lambda texto, mayus: iter([("signed on the fifteenth of 2026", "ok"),
                                               ("signed on the fifteenth of March 2026", "ok")])
    assert t._trozo(fuente) == ("signed on the fifteenth of March 2026", "ok") and t._alertas == []
    t._candidatos = lambda texto, mayus: iter([("signed on the fifteenth of 2026", "ok")])
    assert t._trozo(fuente) == ("signed on the fifteenth of 2026", "ok") and t._alertas == ["marzo"]
