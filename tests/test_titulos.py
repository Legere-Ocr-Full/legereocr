"""Niveles de título por documento (post/titulos.py) y su integración en el Markdown."""
from legereocr.post.titulos import Observacion, avance, construir, profundidad_numeracion
from legereocr.salidas.markdown import OpcionesMd, markdown_pagina
from legereocr.tipos import Linea, Pagina, Transformacion


def test_profundidad_numeracion():
    assert profundidad_numeracion("1. Introducción") == 1
    assert profundidad_numeracion("1.1 Alcance") == 2
    assert profundidad_numeracion("2.3.4. Detalle") == 3
    assert profundidad_numeracion("IV. Resultados") == 1
    assert profundidad_numeracion("A) Anexo") == 2
    assert profundidad_numeracion("a) punto") == 3
    assert profundidad_numeracion("Resumen del informe") == 0
    assert profundidad_numeracion("2026 fue un buen año") == 0


def test_clases_de_tamano_del_documento():
    obs = [Observacion("Título", 2.0), Observacion("Otro título", 1.95),
           Observacion("Sección", 1.5), Observacion("Subsección", 1.25)]
    escala = construir(obs)
    assert escala.nivel("Título", 2.0) == 1
    assert escala.nivel("Otro título", 1.95) == 1
    assert escala.nivel("Sección", 1.5) == 2
    assert escala.nivel("Subsección", 1.25) == 3


def test_numeracion_baja_el_nivel_dentro_de_la_misma_clase():
    obs = [Observacion("1. Primero", 1.4), Observacion("1.1 Detalle", 1.4), Observacion("1.1.1 Fino", 1.4)]
    escala = construir(obs)
    assert [escala.nivel(o.texto, o.ratio) for o in obs] == [1, 2, 3]


def test_negrita_de_cuerpo_queda_debajo_de_todas_las_clases():
    escala = construir([Observacion("Grande", 2.0), Observacion("Mediano", 1.4)])
    assert escala.nivel("Pequeño en negrita", 1.0, negrita=True) == 3
    assert escala.nivel("Pequeño sin negrita", 1.0, negrita=False) == 2


def test_sin_titulos_no_falla():
    assert construir([]).nivel("x", 1.5) == 1


def _linea(texto, x0, y0, x1, y1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.99, palabras=[], orden=-1)


def _titulo(texto, x0, y0, alto):
    """Título cuya letra mide ``alto / 30`` veces la del cuerpo de los casos de abajo (cuerpo de 30 px de alto).

    El tamaño se mide por el ancho de la letra: el ancho de la caja sale de la letra, no de un valor al azar."""
    letra_cuerpo = 800 / avance("Texto del cuerpo uno dos tres cuatro.") * 1000
    return _linea(texto, x0, y0, x0 + avance(texto) * letra_cuerpo * (alto / 30) / 1000, y0 + alto)


def test_markdown_usa_niveles_del_documento():
    lineas = [
        _titulo("Informe anual", 100, 100, 90),               # 90 px: nivel 1
        _titulo("1. Resumen general", 100, 260, 60),          # 60 px: nivel 2
        _linea("Texto del cuerpo uno dos tres cuatro.", 100, 380, 900, 410),
        _linea("segunda línea del cuerpo cinco seis siete.", 100, 415, 900, 445),
        _titulo("1.1 Alcance", 100, 520, 60),                 # 60 px, mismo tamaño: un nivel más
        _linea("Más texto de cuerpo ocho nueve diez once.", 100, 640, 900, 670),
        _linea("y la línea final del cuerpo doce trece.", 100, 675, 900, 705),
    ]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())
    md = markdown_pagina(pagina, OpcionesMd(titulos=True))
    renglones = [r for r in md.splitlines() if r.startswith("#")]
    assert renglones[0].startswith("# Informe")
    assert any(r.startswith("## 1. Resumen") for r in renglones)
    assert any(r.startswith("### 1.1 Alcance") for r in renglones)


def test_entero_sin_punto_es_raiz_de_la_numeracion():
    assert profundidad_numeracion("1 Introducción") == 1
    assert profundidad_numeracion("2026 Informe del periodo") == 0
    obs = [Observacion(t, 1.6) for t in ("1 Marco", "1.1 Teoría", "1.1.1 Definición", "1.1.1.1 Caso")]
    escala = construir(obs)
    assert [escala.nivel(o.texto, o.ratio) for o in obs] == [1, 2, 3, 4]


def test_niveles_sin_saltos_con_profundidades_discontinuas():
    obs = [Observacion("1. Parte", 1.5), Observacion("1.1.1 Muy fino", 1.5)]
    escala = construir(obs)
    assert [escala.nivel(o.texto, o.ratio) for o in obs] == [1, 2]


def test_dominio_resuelve_jerarquia_a_misma_altura():
    from legereocr.dominios.es_legal import profundidad_titulo
    textos = ["CAPITULO I", "ARTICULO 1", "ARTICULO 2", "CAPITULO II", "ARTICULO 3"]
    obs = [Observacion(t, 1.5) for t in textos]
    assert [construir(obs).nivel(t, 1.5) for t in textos] == [1, 1, 1, 1, 1]      # núcleo: sin palabras legales
    escala = construir(obs, profundidad_titulo)
    assert [escala.nivel(t, 1.5) for t in textos] == [1, 2, 2, 1, 2]


def test_profundidad_titulo_es_legal():
    from legereocr.dominios.es_legal import profundidad_titulo
    assert profundidad_titulo("Artículo 12.") == profundidad_titulo("CLAUSULA PRIMERA. OBJETO")
    assert profundidad_titulo("CAPITULO II") < profundidad_titulo("SECCION 1") < profundidad_titulo("ARTICULO 3")
    assert profundidad_titulo("PARAGRAFO PRIMERO") > profundidad_titulo("ARTICULO 3")
    assert profundidad_titulo("Título del contrato") == 0
    assert profundidad_titulo("Resumen de hallazgos") == 0


def test_markdown_con_dominio_usa_su_profundidad():
    lineas = [
        _linea("CAPITULO I", 100, 100, 600, 160),
        _linea("Texto del cuerpo uno dos tres cuatro.", 100, 260, 900, 290),
        _linea("segunda línea del cuerpo cinco seis siete.", 100, 295, 900, 325),
        _linea("ARTICULO 1", 100, 420, 600, 480),
        _linea("Más texto de cuerpo ocho nueve diez once.", 100, 580, 900, 610),
        _linea("y la línea final del cuerpo doce trece.", 100, 615, 900, 645),
    ]
    pagina = Pagina(indice=0, ancho=1000, alto=1400, lineas=lineas, transformacion=Transformacion())
    plano = [r for r in markdown_pagina(pagina, OpcionesMd()).splitlines() if r.startswith("#")]
    legal = [r for r in markdown_pagina(pagina, OpcionesMd(dominio="es-legal")).splitlines() if r.startswith("#")]
    assert plano == ["# CAPITULO I", "# ARTICULO 1"]
    assert legal == ["# CAPITULO I", "## ARTICULO 1"]


def test_negrita_de_cuerpo_numerada_baja_un_nivel_por_profundidad():
    obs = [Observacion("1. Introducción", 1.05, True), Observacion("1.1 Detalle", 1.05, True),
           Observacion("1.1.1 Punto fino", 1.05, True), Observacion("2. Método", 1.05, True)]
    escala = construir(obs)
    assert [escala.nivel(o.texto, o.ratio, o.negrita) for o in obs] == [1, 2, 3, 1]


def test_rotulo_del_tamano_del_cuerpo_sin_negrita_no_toma_el_nivel_del_titulo_principal():
    escala = construir([Observacion("Distribuidora Ejemplo", 1.66), Observacion("Observaciones:", 1.02)])
    assert escala.nivel("Distribuidora Ejemplo", 1.66) == 1
    assert escala.nivel("Observaciones:", 1.02) == 2
    assert construir([Observacion("Observaciones:", 1.02)]).nivel("Observaciones:", 1.02) == 1   # sin otras clases, sigue en 1
