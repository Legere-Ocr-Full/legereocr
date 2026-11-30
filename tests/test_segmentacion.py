"""Partición de lotes (``legereocr.segmentacion``, ficha 10): páginas sintéticas armadas a mano, sin modelos."""
import json

import numpy as np
import pytest

from legereocr import limites, segmentacion
from legereocr.segmentacion import proponer_cortes
from legereocr.tipos import Linea, Pagina, Transformacion


def _linea(texto, y, h=30):
    return Linea(texto=texto, caja=(100.0, float(y), 700.0, float(y + h)), confianza=0.95, palabras=[])


def pagina(i, *, textos=None, folio=None, blanco=False, codigos=None, titulo=None, ancho=1240, alto=1754,
           franja=None):
    lineas = []
    if franja:
        lineas.append(_linea(franja, 40, 28))
    if titulo:
        lineas.append(_linea(titulo, 200, 60))
    for k, t in enumerate(textos if textos is not None else [f"linea {k} del cuerpo" for k in range(29)]):
        lineas.append(_linea(t, 400 + 40 * k))
    if blanco:
        lineas = []
    diag = {}
    if folio:
        diag["folio"] = folio
    if codigos:
        diag["codigos"] = [{"tipo": "QRCode", "texto": c, "caja": [0, 0, 1, 1]} for c in codigos]
    cal = {"en_blanco": True} if blanco else {"en_blanco": False}
    return Pagina(indice=i, ancho=ancho, alto=alto, lineas=lineas, transformacion=Transformacion(),
                  diagnostico=diag, calidad=cal)


def f(valor, total=None):
    return {"valor": valor, "numeracion": "arabigo", "formato": "palabra", "total": total, "confianza": 0.95}


def test_sin_paginas_y_una_pagina():
    assert proponer_cortes([]).tramos == []
    p = proponer_cortes([pagina(0)])
    assert p.cortes == [] and [(t.desde, t.hasta) for t in p.tramos] == [(0, 0)]


def test_solo_hojas_vacias_no_revienta():
    p = proponer_cortes([pagina(i, blanco=True) for i in range(3)])
    assert p.cortes == []


def test_foliacion_reinicio_y_continuidad():
    pags = [pagina(0, folio=f(1, 3)), pagina(1, folio=f(2, 3)), pagina(2, folio=f(3, 3)),
            pagina(3, folio=f(1, 2)), pagina(4, folio=f(2, 2))]
    p = proponer_cortes(pags)
    assert p.indices_de_corte() == [3]
    assert [(t.desde, t.hasta) for t in p.tramos] == [(0, 2), (3, 4)]
    nombres = {s.nombre for s in p.cortes[0].senales}
    assert {"folio_uno", "serie_cerrada"} <= nombres
    assert p.cortes[0].puntaje > 0.8


def test_folio_continuo_no_corta_aunque_haya_hoja_en_blanco():
    pags = [pagina(0, folio=f(1)), pagina(1, folio=f(2)), pagina(2, blanco=True), pagina(3, folio=f(3)),
            pagina(4, folio=f(4))]
    p = proponer_cortes(pags)
    assert p.cortes == []
    assert [(t.desde, t.hasta) for t in p.tramos] == [(0, 4)]


def test_hoja_en_blanco_entre_documentos_sin_numeracion():
    pags = [pagina(0, titulo="INFORME ALFA"), pagina(1), pagina(2, blanco=True), pagina(3, titulo="ACTA BETA"),
            pagina(4)]
    p = proponer_cortes(pags)
    assert p.indices_de_corte() == [3]
    assert p.separadoras == [2]
    assert [(t.desde, t.hasta) for t in p.tramos] == [(0, 1), (3, 4)]


def test_hoja_separadora_con_codigo_y_rotulo_que_cambia():
    pags = [pagina(0, codigos=["A1"]), pagina(1), pagina(2, textos=["SEPARADOR"], codigos=["SEP1"]),
            pagina(3, codigos=["B2"]), pagina(4)]
    p = proponer_cortes(pags)
    assert p.indices_de_corte() == [3]
    assert 2 in p.separadoras
    # el mismo rótulo en todas las páginas del documento no corta
    q = proponer_cortes([pagina(0, codigos=["A1"]), pagina(1, codigos=["A1"]), pagina(2, codigos=["A1"])])
    assert q.cortes == []


def test_codigo_distinto_en_cada_pagina_se_ignora():
    pags = [pagina(i, codigos=[f"hoja{i}"]) for i in range(8)]
    assert proponer_cortes(pags).cortes == []


def test_cambio_de_orientacion():
    pags = [pagina(0), pagina(1), pagina(2, ancho=1754, alto=1240, titulo="PLANO"), pagina(3, ancho=1754, alto=1240)]
    p = proponer_cortes(pags)
    assert 2 in p.indices_de_corte()


def test_titulo_solo_no_alcanza():
    pags = [pagina(0, titulo="INFORME UNO"), pagina(1), pagina(2, titulo="INFORME DOS")]
    p = proponer_cortes(pags)
    assert p.cortes == []


def _tira(semilla):
    v = np.random.default_rng(semilla).normal(size=640).astype(np.float32)
    return v / np.linalg.norm(v)


def test_membrete_se_aprende_del_lote():
    marco = _tira(1)
    ras = [{"tira": marco}, {"tira": _tira(9)}, {"tira": _tira(10)}, {"tira": marco}, {"tira": _tira(11)},
           {"tira": _tira(12)}, {"tira": marco}, {"tira": _tira(13)}]
    pags = [pagina(0, folio=f(1, 3)), pagina(1, folio=f(2, 3)), pagina(2, folio=f(3, 3)), pagina(3, folio=f(1, 3)),
            pagina(4, folio=f(2, 3)), pagina(5, folio=f(3, 3)), pagina(6), pagina(7)]
    sin = proponer_cortes(pags, None)
    con = proponer_cortes(pags, ras)
    puntaje = {c.pagina: c.puntaje for c in con.cortes + con.dudosos}
    antes = {c.pagina: c.puntaje for c in sin.cortes + sin.dudosos}
    assert any(s.nombre == "arranque" for c in con.cortes + con.dudosos for s in c.senales)
    assert puntaje.get(6, 0) > antes.get(6, 0)


def test_cabecera_en_todas_las_paginas_no_aporta():
    marco = _tira(5)
    ras = [{"tira": marco} for _ in range(6)]
    pags = [pagina(i, folio=f(i + 1)) for i in range(6)]
    p = proponer_cortes(pags, ras)
    assert p.cortes == []


def test_ablacion_apaga_el_grupo():
    pags = [pagina(0, folio=f(1, 2)), pagina(1, folio=f(2, 2)), pagina(2, folio=f(1, 2)), pagina(3, folio=f(2, 2))]
    assert proponer_cortes(pags).indices_de_corte() == [2]
    assert proponer_cortes(pags, desactivar=("folio",)).indices_de_corte() == []


def test_variable_de_ablacion(monkeypatch):
    pags = [pagina(0, folio=f(1, 2)), pagina(1, folio=f(2, 2)), pagina(2, folio=f(1, 2))]
    monkeypatch.setenv("LEGERE_LOTE_SENALES_OFF", "folio, otro")
    assert proponer_cortes(pags).cortes == []


def test_umbral_por_entorno(monkeypatch):
    pags = [pagina(0, titulo="INFORME UNO"), pagina(1), pagina(2, titulo="INFORME DOS")]
    assert proponer_cortes(pags).indices_de_corte() == []
    monkeypatch.setenv("LEGERE_LOTE_UMBRAL", "0.02")
    prop = proponer_cortes(pags)
    assert prop.umbral == 0.02 and 2 in prop.indices_de_corte()
    monkeypatch.setenv("LEGERE_LOTE_UMBRAL", "basura")
    assert proponer_cortes(pags).umbral == 0.5


def test_dominio_es_legal_suma_y_sin_dominio_no():
    pags = [pagina(0, titulo="INFORME UNO"), pagina(1),
            pagina(2, textos=["ACTA DE REUNION", "otra", "otra"] + ["x"] * 8)]
    sin = proponer_cortes(pags, umbral=0.01)
    con = proponer_cortes(pags, dominio="es-legal", umbral=0.01)
    assert not any(s.grupo == "dominio" for c in sin.cortes + sin.dudosos for s in c.senales)
    assert any(s.grupo == "dominio" for c in con.cortes + con.dudosos for s in c.senales)


def test_el_nucleo_no_lleva_palabras_de_dominio():
    import re
    from pathlib import Path
    texto = Path(segmentacion.__file__).read_text(encoding="utf-8")
    assert not re.search(r"CONTRATO|NIT|MUNICIPIO|CDP", texto)


def test_no_modifica_las_paginas_y_se_serializa():
    pags = [pagina(0, folio=f(1, 2)), pagina(1, folio=f(2, 2)), pagina(2, folio=f(1, 1))]
    antes = [(p.indice, dict(p.diagnostico), len(p.lineas)) for p in pags]
    prop = proponer_cortes(pags)
    assert antes == [(p.indice, dict(p.diagnostico), len(p.lineas)) for p in pags]
    d = json.loads(json.dumps(prop.a_dict()))
    assert d["propuesta"] is True and d["n_paginas"] == 3


def test_indices_son_los_de_pagina_no_la_posicion():
    pags = [pagina(10, folio=f(1, 1)), pagina(11, folio=f(1, 1))]
    assert proponer_cortes(pags).indices_de_corte() == [11]


def test_entrada_hostil_miles_de_paginas_y_tope(monkeypatch):
    miles = [pagina(i, folio=f(i % 7 + 1)) for i in range(3000)]
    prop = proponer_cortes(miles)
    assert prop.n_paginas == 3000 and len(prop.tramos) == len(prop.cortes) + 1
    monkeypatch.setenv(limites.VAR_MAX_PAGINAS, "10")
    with pytest.raises(limites.SeguridadError):
        proponer_cortes(miles)


def test_paginas_degeneradas():
    raras = [Pagina(indice=0, ancho=0, alto=0, lineas=[], transformacion=Transformacion()),
             Pagina(indice=1, ancho=-5, alto=0, lineas=[_linea("x", 0, 0)], transformacion=Transformacion(),
                    diagnostico={"folio": "basura", "codigos": [{"sin": "texto"}]}),
             pagina(2)]
    proponer_cortes(raras, [{}, {"tira": None, "tono": None}, {}])


def test_rasgos_imagen_tira_y_tono():
    papel = np.full((300, 220, 3), 250, np.uint8)
    papel[10:30, 20:200] = 20                              # membrete en la franja superior
    r = segmentacion.rasgos_imagen(papel)
    assert r["tira"] is not None and abs(float(np.linalg.norm(r["tira"])) - 1.0) < 1e-3
    vacia = segmentacion.rasgos_imagen(np.full((300, 220), 255, np.uint8))
    assert vacia["tira"] is None
    assert segmentacion.rasgos_imagen(np.zeros((0, 0), np.uint8)) == {}
    girada = segmentacion.rasgos_imagen(np.rot90(papel, 1).copy(), rotacion=90)
    assert girada["tira"] is not None


def test_resumen_texto_muestra_1_based():
    pags = [pagina(0, folio=f(1, 1)), pagina(1, folio=f(1, 1))]
    txt = segmentacion.resumen_texto(proponer_cortes(pags))
    assert "documento 2: páginas 2-2" in txt and "PROPUESTA" in txt


def test_cli_registra_cortes():
    from legereocr import cli
    args = cli.construir_parser().parse_args(["cortes", "x.pdf", "--umbral", "0.4", "--dominio", "es-legal"])
    assert args.umbral == 0.4 and args.funcion is segmentacion._cmd_cortes


def test_api_expone_partir_lote():
    from legereocr import Legere
    assert callable(Legere.partir_lote)


def test_anexo_con_otra_numeracion_no_corta_pero_una_pagina_sin_marca_si():
    def lote(con_marca):
        paginas = [pagina(i, folio=f(i + 1, 4)) for i in range(4)]
        anexo = pagina(4)
        if con_marca:
            anexo.lineas.append(_linea("Anexo A - 1", 1600, 28))
        return paginas + [anexo]
    assert proponer_cortes(lote(True)).indices_de_corte() == []
    assert proponer_cortes(lote(False)).indices_de_corte() == [4]


def _doc_con_anexo(titulo=None, anuncio=None):
    cuerpo = [f"linea {k} del cuerpo" for k in range(28)]
    paginas = [pagina(i, folio=f(i + 1, 4)) for i in range(3)]
    paginas.append(pagina(3, folio=f(4, 4), textos=cuerpo + ([anuncio] if anuncio else [])))
    paginas.append(pagina(4, folio=f(1), titulo=titulo))
    return paginas


def test_anexo_por_titulo_o_anuncio_no_corta():
    assert proponer_cortes(_doc_con_anexo()).indices_de_corte() == [4]
    p = proponer_cortes(_doc_con_anexo(titulo="Apéndice B"))
    assert p.indices_de_corte() == []
    def senales(anuncio):
        p = proponer_cortes(_doc_con_anexo(anuncio=anuncio), umbral=0.01)
        return {s.nombre for c in p.cortes for s in c.senales}
    assert "anexo_anunciado" in senales("Ver el anexo adjunto.")
    # nombrar un anexo sin anunciarlo (sin verbo de remisión) no cuenta
    assert "anexo_anunciado" not in senales("El anexo de ayer fue largo")


def test_vocabulario_de_anexo_configurable():
    pags = _doc_con_anexo(titulo="Planilla 7")
    assert proponer_cortes(pags).indices_de_corte() == [4]
    assert proponer_cortes(pags, vocabulario={"anexo": ["planilla"]}).indices_de_corte() == []


def test_apertura_empuja_corte_sin_titulo_ni_folio():
    cuerpo = [f"linea {k} del cuerpo" for k in range(26)]
    sin = [pagina(i) for i in range(4)]
    con = [pagina(0), pagina(1),
           pagina(2, textos=["Asunto: otra cosa"] + cuerpo), pagina(3)]
    assert proponer_cortes(sin).indices_de_corte() == []
    sen = {s.nombre for c in proponer_cortes(con, umbral=0.2).cortes for s in c.senales}
    assert "apertura_nueva" in sen


def test_anexo_a_la_resolucion_es_documento_aparte_y_anexo_numerado_no():
    # «Anexo a la resolución...» nombra un documento nuevo: el título de anexo no lo protege del corte
    assert proponer_cortes(_doc_con_anexo(titulo="Anexo a la resolución 45")).indices_de_corte() == [4]
    assert proponer_cortes(_doc_con_anexo(titulo="Anexo al contrato")).indices_de_corte() == [4]
    # el anexo con número, romano o letra sigue sin cortar
    for titulo in ("ANEXO II", "Anexo No. 3", "ANEXOS"):
        assert proponer_cortes(_doc_con_anexo(titulo=titulo)).indices_de_corte() == [], titulo


def _una_pagina(i, titulo, n_lineas=9):
    lineas = [_linea(titulo, 110, 36)]            # letra apenas 1.2 veces la del cuerpo (escaneos reales)
    lineas += [_linea(f"texto {k} del cuerpo de la hoja", 300 + 45 * k) for k in range(n_lineas)]
    return Pagina(indice=i, ancho=1240, alto=1754, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={}, calidad={"en_blanco": False})


def test_lote_de_hojas_sueltas_con_titulo_distinto_se_parte():
    titulos = ["ACTA DE INICIO DEL CONTRATO", "CERTIFICADO DE DISPONIBILIDAD PRESUPUESTAL",
               "REGISTRO PRESUPUESTAL", "ACTA DE INICIO DEL CONTRATO"]
    p = proponer_cortes([_una_pagina(i, t) for i, t in enumerate(titulos)])
    assert [c.pagina for c in p.cortes] == [1, 2, 3]
    assert any("título con texto nuevo" in s.detalle for c in p.cortes for s in c.senales if s.nombre == "arranque")


def test_el_mismo_titulo_repetido_en_cada_hoja_no_corta():
    p = proponer_cortes([_una_pagina(i, "INFORME DE GESTION MENSUAL") for i in range(4)])
    assert p.cortes == []
