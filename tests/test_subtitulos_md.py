"""Subtítulos numerados que la red de layout no marcó (G5) y títulos falsos de la ruta por geometría, sin modelo."""

from legereocr.post.orden_red import Region
from legereocr.post.titulos import Observacion, construir, profundidad_subtitulo
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.salidas.md_regiones import ConfigRegiones
from legereocr.tipos import Linea, Pagina, Transformacion


PREVIO = ConfigRegiones(subtitulos="off", sub_aisladas=False, sub_niveles=False, sub_antetitulo=0, sub_estilo="off")   # el Markdown anterior a G5


def _l(texto, x0, y0, x1, y1, orden=-1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[], orden=orden)


def _pagina(lineas, regiones=None):
    p = Pagina(indice=0, ancho=600, alto=800, lineas=lineas, transformacion=Transformacion())
    if regiones is not None:
        p.regiones = regiones
    return p


def test_profundidad_subtitulo():
    assert profundidad_subtitulo("2.9. Removal of sulfur and lipids") == 2
    assert profundidad_subtitulo("3.1 Soxhlet extraction") == 2
    assert profundidad_subtitulo("4.1.1.1 Incertidumbre del patron") == 4
    assert profundidad_subtitulo("4.1.1.1.3 容量瓶体积定值") == 5
    # no son encabezados: cifras, unidades, miles, frase con punto, mas de 14 palabras
    assert profundidad_subtitulo("2.5 Gy dose was applied") == 0
    assert profundidad_subtitulo("7.000 languages are spoken") == 0
    assert profundidad_subtitulo("3.1. The sample was dissolved in water.") == 0
    assert profundidad_subtitulo("3.1. " + "palabra " * 15) == 0
    # familias: el entero y las letras solo si se piden
    assert profundidad_subtitulo("3. Results and discussion") == 0
    assert profundidad_subtitulo("3. Results and discussion", "entero") == 1
    assert profundidad_subtitulo("III. Metodo", "todas") == 1


def _articulo(con_regiones=True):
    cuerpo = ["Texto del cuerpo que llena todo el ancho de la columna una", "Texto del cuerpo que llena todo el ancho de la columna dos"]
    lineas = [_l(cuerpo[0], 50, 100, 300, 112), _l(cuerpo[1], 50, 114, 300, 126),
              _l("2.9. Removal of sulfur", 50, 140, 160, 152),
              _l(cuerpo[0].replace("una", "tres"), 50, 154, 300, 166), _l(cuerpo[1].replace("dos", "cuatro"), 50, 168, 300, 180),
              _l("3.1. Soxhlet extraction", 50, 200, 170, 212),
              _l(cuerpo[0].replace("una", "cinco"), 50, 214, 300, 226), _l(cuerpo[1].replace("dos", "seis"), 50, 228, 300, 240)]
    for i, l in enumerate(lineas):
        l.orden = i
    regiones = [Region("text", 0.9, (40, 95, 310, 245), 1.0)] if con_regiones else None
    return _pagina(lineas, regiones)


def test_subtitulo_numerado_dentro_de_una_region_de_texto_sale_titulo():
    sin = markdown_pagina(_articulo(), OpcionesMd(regiones=PREVIO))
    assert "#" not in sin                                           # la red lo dejo como texto: lo de antes
    con = markdown_pagina(_articulo(), OpcionesMd())          # el defecto promueve
    lineas = con.split("\n\n")
    assert "# 2.9. Removal of sulfur" in lineas
    assert "# 3.1. Soxhlet extraction" in lineas
    assert all(not p.startswith("#") for p in lineas if "cuerpo" in p)       # el cuerpo sigue siendo texto
    texto = " ".join(lineas)
    for palabra in ("tres", "cuatro", "cinco", "seis"):                      # no se pierde ninguna linea al partir la region
        assert palabra in texto


def test_nivel_por_profundidad_en_titulos_del_tamano_del_cuerpo():
    escala = construir([Observacion("3. Results", 1.0), Observacion("3.1. Soxhlet", 1.0)], numerados_cuerpo=True)
    assert escala.nivel("3. Results", 1.0) == 1
    assert escala.nivel("3.1. Soxhlet", 1.0) == 2
    # sin la opcion, el comportamiento anterior: todo nivel 1
    previa = construir([Observacion("3. Results", 1.0), Observacion("3.1. Soxhlet", 1.0)])
    assert previa.nivel("3.1. Soxhlet", 1.0) == 1


def test_subtitulo_no_se_promueve_en_cabecera_ni_si_llega_al_margen():
    p = _articulo()
    p.regiones = [Region("header", 0.9, (40, 95, 310, 245), 1.0)]
    cfg = OpcionesMd()
    assert "#" not in markdown_pagina(p, cfg)                       # una cabecera corrida no es un subtitulo
    larga = _pagina([_l("2.9. Una linea que llega hasta el borde derecho de la columna entera", 50, 100, 300, 112),
                     _l("Texto del cuerpo que llena todo el ancho de la columna una", 50, 114, 300, 126)],
                    [Region("text", 0.9, (40, 95, 310, 130), 1.0)])
    assert "#" not in markdown_pagina(larga, cfg)


def test_linea_aislada_corta_antes_de_un_parrafo_es_titulo_solo_si_se_pide():
    lineas = [_l("Marine technology", 50, 100, 150, 114), _l("Texto del cuerpo que llena todo el ancho de la columna una", 50, 130, 300, 142),
              _l("Texto del cuerpo que llena todo el ancho de la columna dos", 50, 144, 300, 156),
              _l("Texto del cuerpo que llena todo el ancho de la columna tres", 50, 158, 300, 170),
              _l("Texto del cuerpo que llena todo el ancho de la columna cuatro", 50, 172, 300, 184)]
    for i, l in enumerate(lineas):
        l.orden = i
    regiones = [Region("text", 0.9, (40, 95, 160, 118), 1.0), Region("text", 0.9, (40, 125, 310, 190), 2.0)]
    assert "#" not in markdown_pagina(_pagina(lineas, regiones), OpcionesMd(regiones=PREVIO))
    cfg = OpcionesMd(regiones=ConfigRegiones(sub_aisladas=True, sub_alto=1.0, sub_corta=0.7))
    assert markdown_pagina(_pagina(lineas, regiones), cfg).split("\n\n")[0] == "# Marine technology"


def test_geometria_demote_titulos_falsos_pero_no_los_numerados():
    # el cuerpo mide 12 de alto; las tres lineas «altas» (caja de 20) tienen letra del tamaño del cuerpo
    cuerpo = [_l("Texto del cuerpo que llena todo el ancho de la columna " + n, 50, 100 + 14 * i, 300, 112 + 14 * i)
              for i, n in enumerate(["uno", "dos", "tres", "cuatro", "cinco", "seis"])]
    falso = _l("continuacion de una frase que sigue", 50, 400, 250, 420)
    cifra = _l("20.5", 50, 600, 90, 620)
    numerado = _l("2.1 Metodo de trabajo del lote", 50, 750, 250, 770)
    p = _pagina(cuerpo + [falso, cifra, numerado])
    base = markdown_pagina(p, OpcionesMd(titulo_geo_min=0.0))
    con = markdown_pagina(p, OpcionesMd())
    assert "# continuacion" in base or "# 20.5" in base            # la geometria los marcaba
    assert "# continuacion" not in con and "# 20.5" not in con
    assert "2.1 Metodo de trabajo del lote" in con.replace("# ", "")
