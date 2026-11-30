"""Markdown por regiones de PP-DocLayoutV3 (salidas.md_regiones), sin modelo."""

from legereocr.post.orden_red import Region
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.salidas.md_regiones import BloqueFigura, BloqueRegion, ConfigRegiones, bloques_por_regiones
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion


def _l(texto, x0, y0, x1, y1, orden=-1, palabras=None):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=palabras or [], orden=orden)


def _pagina(lineas, regiones=None):
    p = Pagina(indice=0, ancho=600, alto=800, lineas=lineas, transformacion=Transformacion())
    if regiones is not None:
        p.regiones = regiones
    return p


def _dos_parrafos_pegados():
    # sin hueco vertical entre ellos: la geometría los funde; la red los separa
    return [_l("primer parrafo linea uno", 50, 100, 300, 120, 0), _l("primer parrafo linea dos", 50, 124, 300, 144, 1),
            _l("segundo parrafo linea uno", 50, 148, 300, 168, 2), _l("segundo parrafo linea dos", 50, 172, 300, 192, 3)]


def test_un_parrafo_por_region_aunque_la_geometria_los_funda():
    lineas = _dos_parrafos_pegados()
    regiones = [Region("text", 0.9, (40, 95, 310, 146), 1.0), Region("text", 0.9, (40, 147, 310, 196), 2.0)]
    md = markdown_pagina(_pagina(lineas, regiones), OpcionesMd())
    assert md.split("\n\n") == ["primer parrafo linea uno primer parrafo linea dos",
                                "segundo parrafo linea uno segundo parrafo linea dos"]


def test_sin_regiones_o_sin_opcion_no_cambia_nada():
    lineas = _dos_parrafos_pegados()
    regiones = [Region("text", 0.9, (40, 95, 310, 146), 1.0), Region("text", 0.9, (40, 147, 310, 196), 2.0)]
    base = markdown_pagina(_pagina(lineas), OpcionesMd(regiones=None))
    assert markdown_pagina(_pagina(lineas, regiones), OpcionesMd(regiones=None)) == base   # opción apagada
    assert markdown_pagina(_pagina(lineas), OpcionesMd()) == base                          # defecto sin regiones
    assert markdown_pagina(_pagina(lineas, []), OpcionesMd()) == base   # sin regiones


def test_titulo_y_grafico_y_huerfanas():
    lineas = [_l("Titulo grande", 50, 40, 400, 80, 0), _l("texto del cuerpo", 50, 100, 300, 120, 1),
              _l("rotulo dentro de la figura", 50, 300, 300, 320, 2), _l("suelta fuera de toda region", 50, 500, 400, 520, 3)]
    regiones = [Region("doc_title", 0.9, (40, 30, 410, 90), 1.0), Region("text", 0.9, (40, 95, 310, 130), 2.0),
                Region("image", 0.9, (40, 290, 310, 330), 3.0)]
    bloques = bloques_por_regiones(lineas, [], regiones, ConfigRegiones(grafico="descartar"))
    assert [b.tipo for b in bloques] == ["titulo", "parrafo", "parrafo"]
    textos = [b.lineas[0].texto for b in bloques]
    assert "rotulo dentro de la figura" not in textos and "suelta fuera de toda region" in textos
    sin = bloques_por_regiones(lineas, [], regiones, ConfigRegiones(huerfanas="descartar"))
    assert [b.lineas[0].texto for b in sin] == ["Titulo grande", "texto del cuerpo", "rotulo dentro de la figura"]
    assert isinstance(bloques[1], BloqueRegion)


def test_linea_que_cruza_dos_columnas_se_parte_por_palabras():
    pals = [Palabra("izq", (50, 100, 100, 120), 0.9), Palabra("uno", (105, 100, 150, 120), 0.9),
            Palabra("der", (320, 100, 370, 120), 0.9), Palabra("dos", (375, 100, 420, 120), 0.9)]
    cruzada = _l("izq uno der dos", 50, 100, 420, 120, 0, palabras=pals)
    regiones = [Region("text", 0.9, (40, 90, 200, 130), 1.0), Region("text", 0.9, (300, 90, 440, 130), 2.0)]
    bloques = bloques_por_regiones([cruzada], [], regiones, ConfigRegiones(partir=True))
    assert [b.lineas[0].texto for b in bloques] == ["izq uno", "der dos"]
    # sin partir: la línea entera va a la región de su centro
    entera = bloques_por_regiones([cruzada], [], regiones, ConfigRegiones(partir=False))
    assert [b.lineas[0].texto for b in entera] == ["izq uno der dos"]


def test_orden_de_la_red_o_de_las_lineas():
    lineas = [_l("a", 50, 100, 300, 120, 0), _l("b", 50, 200, 300, 220, 1)]
    regiones = [Region("text", 0.9, (40, 95, 310, 130), 2.0), Region("text", 0.9, (40, 195, 310, 230), 1.0)]
    assert [b.lineas[0].texto for b in bloques_por_regiones(lineas, [], regiones, ConfigRegiones())] == ["a", "b"]
    assert [b.lineas[0].texto for b in bloques_por_regiones(lineas, [], regiones, ConfigRegiones(orden="v3"))] == ["b", "a"]


def test_recuadro_inline_formula_no_roba_la_linea_a_su_parrafo():
    lineas = [_l("primera linea del parrafo", 50, 100, 300, 120, 0), _l("segunda con f(x) dentro", 50, 124, 300, 144, 1),
              _l("tercera linea del parrafo", 50, 148, 300, 168, 2)]
    regiones = [Region("text", 0.9, (40, 95, 310, 175), 1.0), Region("inline_formula", 0.8, (150, 125, 200, 143), 2.0)]
    antes = bloques_por_regiones(lineas, [], regiones, ConfigRegiones(inline="region"))
    assert len(antes) == 2                            # comportamiento anterior: la línea con la fórmula sale aparte
    despues = bloques_por_regiones(lineas, [], regiones, ConfigRegiones())
    assert len(despues) == 1 and len(despues[0].lineas) == 3


def test_partir_tampoco_deja_que_el_recuadro_inline_parta_la_linea():
    pals = [Palabra(texto="izq", caja=(50, 100, 90, 120), confianza=0.99), Palabra(texto="f(x)", caja=(100, 100, 140, 120), confianza=0.99),
            Palabra(texto="uno", caja=(150, 100, 190, 120), confianza=0.99), Palabra(texto="der", caja=(310, 100, 350, 120), confianza=0.99),
            Palabra(texto="dos", caja=(360, 100, 420, 120), confianza=0.99)]
    cruzada = _l("izq f(x) uno der dos", 50, 100, 420, 120, 0, palabras=pals)
    regiones = [Region("text", 0.9, (40, 90, 200, 130), 1.0), Region("text", 0.9, (300, 90, 440, 130), 2.0),
                Region("inline_formula", 0.8, (98, 98, 142, 122), 3.0)]
    texto = bloques_por_regiones([cruzada], [], regiones, ConfigRegiones(partir=True))
    assert [b.lineas[0].texto for b in texto] == ["izq f(x) uno", "der dos"]
    region = bloques_por_regiones([cruzada], [], regiones, ConfigRegiones(partir=True, inline="region"))
    assert len(region) > 2                               # comportamiento anterior: la fórmula en línea fragmenta la línea


def test_margen_descartar_quita_cabecera_e_imagen_de_pie_pero_conserva_la_nota():
    lineas = [_l("encabezado", 50, 10, 300, 30, 0), _l("texto del cuerpo", 50, 100, 300, 120, 1),
              _l("1 nota al pie", 50, 700, 300, 712, 2), _l("logo del pie", 50, 760, 300, 780, 3)]
    regiones = [Region("header", 0.9, (40, 5, 310, 35), 1.0), Region("text", 0.9, (40, 95, 310, 130), 2.0),
                Region("footnote", 0.9, (40, 695, 310, 716), 3.0), Region("footer_image", 0.9, (40, 755, 310, 785), 4.0)]
    sin = bloques_por_regiones(lineas, [], regiones, ConfigRegiones(margen="descartar"))
    assert [b.lineas[0].texto for b in sin] == ["texto del cuerpo", "1 nota al pie"]
    con = bloques_por_regiones(lineas, [], regiones, ConfigRegiones())
    assert len(con) == 4


# ---- texto de gráficas: sin campos falsos ----

def _con_pares(clase):
    lineas = [_l("Total:", 50, 100, 120, 120, 0), _l("124", 200, 100, 260, 120, 1),
              _l("Saldo:", 50, 130, 120, 150, 2), _l("98", 200, 130, 260, 150, 3)]
    return _pagina(lineas, [Region(clase, 0.9, (40, 90, 300, 160), 1.0)])


def test_texto_de_figura_no_arma_campos_pero_el_de_texto_si():
    assert "**Total:**" in markdown_pagina(_con_pares("text"), OpcionesMd())
    for clase in ("image", "chart", "seal"):
        md = markdown_pagina(_con_pares(clase), OpcionesMd(regiones=ConfigRegiones(figura="texto")))
        assert "**" not in md and "Total:" in md and "124" in md and "Saldo:" in md and "98" in md


def test_figura_etiquetas_deja_las_palabras_y_quita_los_renglones_de_solo_numeros():
    lineas = [_l("Ventas por mes", 50, 100, 300, 120, 0), _l("124", 50, 130, 90, 150, 1),
              _l("98 50.5 12%", 100, 130, 250, 150, 2), _l("Enero 2020", 50, 160, 200, 180, 3)]
    pagina = _pagina(lineas, [Region("chart", 0.9, (40, 90, 310, 190), 1.0)])
    cfg = lambda f: OpcionesMd(regiones=ConfigRegiones(figura=f))  # noqa: E731
    assert markdown_pagina(pagina, cfg("etiquetas")) == "Figura: Ventas por mes Enero 2020"
    assert markdown_pagina(pagina, cfg("rotulo")) == "Figura: Ventas por mes 124 98 50.5 12% Enero 2020"
    assert "Figura" not in markdown_pagina(pagina, cfg("texto"))


def test_figura_con_rejilla_de_renglones_largos_no_se_toca():
    lineas = [_l(f"renglon largo de texto numero {i}", 50, 100 + 30 * i, 400, 120 + 30 * i, i) for i in range(5)]
    lineas += [_l("Total:", 50, 270, 120, 290, 5), _l("124", 200, 270, 260, 290, 6)]
    pagina = _pagina(lineas, [Region("image", 0.9, (40, 90, 420, 300), 1.0)])
    bloques = bloques_por_regiones(pagina.lineas, [], pagina.regiones, ConfigRegiones(figura="etiquetas"))
    assert not any(isinstance(b, BloqueFigura) for b in bloques)
    assert markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(figura="etiquetas"))) == \
        markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(figura="campos")))


def test_figura_dispersa_que_envuelve_un_formulario_no_le_quita_sus_campos():
    # verificación 21-oct: la caja de la figura es la unión de sus líneas (marca arriba, pie abajo) y envolvía el texto
    lineas = [_l("MARCA", 30, 20, 350, 40, 0), _l("Total:", 50, 100, 120, 120, 1), _l("124", 200, 100, 260, 120, 2),
              _l("Saldo:", 50, 130, 120, 150, 3), _l("98", 200, 130, 260, 150, 4), _l("PIE", 30, 700, 350, 720, 5)]
    pagina = _pagina(lineas, [Region("image", 0.9, (30, 10, 360, 730), 1.0), Region("text", 0.9, (40, 90, 300, 160), 2.0)])
    md = markdown_pagina(pagina, OpcionesMd(regiones=ConfigRegiones(figura="texto")))
    assert "**Total:** 124" in md and "**Saldo:** 98" in md and "MARCA" in md and "PIE" in md


def test_campo_fuera_de_toda_caja_no_es_de_figura():
    # sin figura que lo contenga, el campo se conserva aunque tampoco caiga en otro bloque (inf <= inf no cuenta)
    from types import SimpleNamespace

    from legereocr.salidas.markdown import _campo_de_figura
    campo = SimpleNamespace(caja_etiqueta=(500, 500, 520, 510))
    assert not _campo_de_figura(campo, [(0, 0, 100, 100)], [(0, 0, 200, 200)])
    assert not _campo_de_figura(campo, [], [])
    assert _campo_de_figura(SimpleNamespace(caja_etiqueta=(10, 10, 20, 20)), [(0, 0, 100, 100)], [])


# ---------------------------------------------------------------- exclusiones opcionales (brecha OmniDocBench)
def _pagina_con_margenes_y_figura():
    lineas = [_l("Encabezado de la revista", 50, 20, 400, 40, 0), _l("cuerpo uno del texto", 50, 100, 400, 120, 1),
              _l("cuerpo dos del texto", 50, 124, 400, 144, 2), _l("rotulo dentro de la figura", 50, 300, 400, 320, 3),
              _l("pie de la pagina", 50, 760, 400, 780, 4)]
    regiones = [Region("header", 0.9, (40, 10, 410, 50), 1.0), Region("text", 0.9, (40, 95, 410, 150), 2.0),
                Region("image", 0.9, (40, 290, 410, 330), 3.0), Region("footer", 0.9, (40, 750, 410, 790), 4.0)]
    return _pagina(lineas, regiones)


def test_exclusiones_opcionales_con_regiones():
    from legereocr.salidas.markdown import markdown
    from legereocr.tipos import Documento
    p = _pagina_con_margenes_y_figura()
    base = markdown_pagina(p, OpcionesMd())
    assert "Encabezado" in base and "pie de la pagina" in base and "rotulo dentro" in base      # defecto: nada se quita
    sin_m = markdown_pagina(p, OpcionesMd(), sin_marginales=True)
    assert "Encabezado" not in sin_m and "pie de la pagina" not in sin_m and "cuerpo uno" in sin_m
    assert "rotulo dentro" in sin_m
    sin_f = markdown_pagina(p, OpcionesMd(), sin_figuras=True)
    assert "rotulo dentro" not in sin_f and "Encabezado" in sin_f
    ambos = markdown_pagina(p, OpcionesMd(), without_margins=True, without_figures=True)      # par inglés
    assert "Encabezado" not in ambos and "rotulo dentro" not in ambos and "cuerpo dos" in ambos
    doc = Documento(paginas=[p], ruta="x", version_pipeline="t")
    assert "Encabezado" not in markdown(doc, sin_marginales=True)
    assert "Encabezado" in markdown(doc)


def test_sin_marginales_sin_regiones_cae_a_la_geometria_y_sin_figuras_no_actua():
    p = _pagina_con_margenes_y_figura()
    p.regiones = None
    base = markdown_pagina(p, OpcionesMd())
    sin_m = markdown_pagina(p, OpcionesMd(), sin_marginales=True)
    assert "Encabezado" not in sin_m and "cuerpo uno" in sin_m
    assert markdown_pagina(p, OpcionesMd(), sin_figuras=True) == base


def test_huerfana_va_tras_la_region_que_la_precede_en_orden_v3():
    """El orden de la red (escala de regiones) y la posición de la línea (escala de líneas) no se mezclan: la línea sin
    región va detrás de la región de la línea anterior, no por delante de todo por tener un índice chico."""
    lineas = [_l("a", 50, 100, 300, 120, 0), _l("h", 50, 300, 300, 320, 1), _l("b", 50, 500, 300, 520, 2)]
    regiones = [Region("text", 0.9, (40, 95, 310, 130), 5.0), Region("text", 0.9, (40, 495, 310, 530), 6.0)]
    bloques = bloques_por_regiones(lineas, [], regiones, ConfigRegiones(orden="v3"))
    assert [b.lineas[0].texto for b in bloques] == ["a", "h", "b"]


def _par_anidado(seg_y0):
    lineas = [_l("el presente certificado se expide a solicitud del area de contratacion", 50, 100, 500, 120, 0),
              _l("y tiene una validez de treinta dias", 50, seg_y0, 300, seg_y0 + 20, 1)]
    regiones = [Region("text", 0.4134, (40, 95, 510, seg_y0 + 26), 1.0),
                Region("text", 0.4123, (45, seg_y0 - 5, 310, seg_y0 + 26), 2.0)]
    return lineas, regiones


def test_region_anidada_de_la_misma_clase_no_parte_el_parrafo():
    lineas, regiones = _par_anidado(124)
    md = markdown_pagina(_pagina(lineas, regiones), OpcionesMd())
    assert md == "el presente certificado se expide a solicitud del area de contratacion y tiene una validez de treinta dias"
    separado = markdown_pagina(_pagina(lineas, regiones), OpcionesMd(regiones=ConfigRegiones(unir_anidadas=False)))
    assert separado.count("\n\n") == 1


def test_region_anidada_con_hueco_de_parrafo_se_respeta():
    lineas, regiones = _par_anidado(190)
    md = markdown_pagina(_pagina(lineas, regiones), OpcionesMd())
    assert md.count("\n\n") == 1
