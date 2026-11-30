r"""Sonda de niveles de título: Legere (`post/titulos.py`) frente a Paddle (`title_level.py`), mismas listas.

Las listas llevan el nivel esperado escrito a mano (no hay verdad de niveles en ningún banco): 10 originales
más casos adversos (títulos que parecen numerados sin serlo, alturas casi iguales, ruido de
medición, un solo título, negrita, inglés, etc.). Cuerpo = 20 px.

Uso:
  .venv\Scripts\python.exe -I benchmark\titulos\sonda_niveles.py legere SALIDA.json
  <venv-paddle>\Scripts\python.exe -I benchmark\titulos\sonda_niveles.py paddle SALIDA.json
  .venv\Scripts\python.exe -I benchmark\titulos\sonda_niveles.py resumen legere.json paddle.json
Modo ``legere_legal``: Legere con la ranura ``profundidad_titulo`` de es-legal."""
import json
import sys
from pathlib import Path

CUERPO = 20
# (nombre, original?, [(texto, alto_px, nivel_esperado, negrita)])
CASOS = [
    ("numerado_decimal_es", 1, [("1. Introduccion", 40, 1), ("1.1 Alcance", 30, 2), ("1.2 Objeto", 30, 2),
                                ("2. Condiciones generales", 40, 1), ("2.1 Plazo", 30, 2), ("2.1.1 Prorroga", 24, 3)]),
    ("romanos_es", 1, [("I. ANTECEDENTES", 40, 1), ("II. CONSIDERACIONES", 40, 1), ("III. RESUELVE", 40, 1)]),
    ("legal_capitulo_articulo_misma_altura", 1, [("CAPITULO I", 30, 1), ("ARTICULO 1", 30, 2), ("ARTICULO 2", 30, 2),
                                                 ("CAPITULO II", 30, 1), ("ARTICULO 3", 30, 2)]),
    ("legal_capitulo_articulo_alturas_distintas", 1, [("CAPITULO I", 40, 1), ("ARTICULO 1", 30, 2),
                                                      ("ARTICULO 2", 30, 2), ("CAPITULO II", 40, 1),
                                                      ("ARTICULO 3", 30, 2)]),
    ("sin_numero_dos_alturas", 1, [("Resumen de hallazgos", 40, 1), ("Metodo de trabajo", 30, 2),
                                   ("Resultados", 40, 1), ("Discusion", 30, 2)]),
    ("titulo_empieza_con_A_es", 1, [("A quien corresponda", 40, 1), ("Antecedentes del caso", 40, 1)]),
    ("titulo_empieza_con_I_en", 1, [("I think therefore I am", 40, 1), ("Related literature", 40, 1)]),
    ("clausulas_ordinales_es", 1, [("CLAUSULA PRIMERA. OBJETO", 30, 1), ("CLAUSULA SEGUNDA. VALOR", 30, 1),
                                   ("PARAGRAFO PRIMERO", 24, 2)]),
    ("pliego_numerado_con_parentesis", 1, [("1) Requisitos habilitantes", 36, 1),
                                           ("2) Criterios de evaluacion", 36, 1)]),
    ("una_sola_altura_numerado_jerarquico", 1, [("3. Obligaciones", 30, 1), ("3.1 Del contratista", 30, 2),
                                                ("3.2 De la entidad", 30, 2)]),
    # --- adversos ---
    ("ruido_de_medicion_misma_clase", 0, [("Panorama general", 40, 1), ("Metodos", 37, 2 - 1), ("Resultados", 41, 1),
                                          ("Subseccion uno", 28, 2), ("Subseccion dos", 30, 2)]),
    ("un_solo_titulo", 0, [("Informe anual de gestion", 36, 1)]),
    ("tres_alturas_sin_numero", 0, [("Gran titulo", 56, 1), ("Capitulo", 40, 2), ("Seccion", 30, 3),
                                    ("Otro capitulo", 40, 2), ("Otra seccion", 30, 3)]),
    ("numero_de_fecha_no_es_titulo_jerarquico", 0, [("2026 Informe del periodo", 36, 1),
                                                    ("Resumen ejecutivo", 36, 1)]),
    ("decimal_en_ingles_con_abstract", 0, [("Abstract", 36, 1), ("1 Introduction", 36, 1), ("1.1 Motivation", 28, 2),
                                           ("2 Related work", 36, 1), ("References", 36, 1)]),
    ("anexos_letras_mayusculas", 0, [("A. Anexo tecnico", 36, 1), ("B. Anexo economico", 36, 1)]),
    ("subnumeracion_sin_padre_visible", 0, [("4.1 Alcance", 30, 1), ("4.2 Plazo", 30, 1)]),
    ("negrita_a_tamano_de_cuerpo", 0, [("Titulo principal", 40, 1), ("Subtitulo en negrita", 20, 2, True),
                                       ("Otro subtitulo en negrita", 21, 2, True)]),
    ("cuatro_niveles_decimales", 0, [("1 Marco", 32, 1), ("1.1 Teoria", 32, 2), ("1.1.1 Definicion", 32, 3),
                                     ("1.1.1.1 Caso", 32, 4)]),
    ("tamano_manda_sobre_numeracion", 0, [("1. Parte", 44, 1), ("2. Parte", 44, 1), ("1.1 Detalle", 30, 2),
                                          ("2.1 Detalle", 30, 2)]),
    ("solo_dos_titulos_distinta_altura_grande_cerca", 0, [("Seccion A", 34, 1), ("Seccion B", 33, 1),
                                                          ("Seccion C", 35, 1)]),
]


def _norm(c):
    t, h, n = c[:3]
    neg = c[3] if len(c) > 3 else None
    return t, h, n, neg


def correr_legere(dominio=False):
    from legereocr.post.titulos import Observacion, construir
    prof = None
    if dominio:
        from legereocr.dominios.es_legal import profundidad_titulo as prof
    out = {}
    for nombre, orig, tit in CASOS:
        tit = [_norm(c) for c in tit]
        obs = [Observacion(t, h / CUERPO, neg) for t, h, _, neg in tit]
        esc = construir(obs, prof)
        niv = [esc.nivel(t, h / CUERPO, neg) for t, h, _, neg in tit]
        out[nombre] = (orig, [n for *_, n, _ in [(0, 0, x[2], 0) for x in tit]], niv)
    return out


def correr_paddle():
    from paddlex.inference.pipelines.layout_parsing.title_level import compute_levels_for_entries
    out = {}
    for nombre, orig, tit in CASOS:
        tit = [_norm(c) for c in tit]
        ent = [{"content": t, "height": h, "level": None} for t, h, _, _ in tit]
        niv = [e["level"] for e in compute_levels_for_entries(ent)]
        out[nombre] = (orig, [x[2] for x in tit], niv)
    return out


def resumen(rutas):
    res = [json.loads(Path(r).read_text(encoding="utf-8")) for r in rutas]
    for nombre, *_ in CASOS:
        orig, esp, _ = res[0][nombre]
        marcas = " ".join(("OK" if r[nombre][2] == esp else "X ") + f" {r[nombre][2]}" for r in res)
        print(f"{nombre:48s}{'o' if orig else 'a'} esp={esp} {marcas}")
    for orig, etq in ((1, "originales"), (0, "adversos"), (None, "todos")):
        fila = []
        for r in res:
            sel = [v for v in r.values() if orig is None or v[0] == orig]
            fila.append(f"{sum(v[1] == v[2] for v in sel)}/{len(sel)}")
        print(etq, *fila)


def main():
    modo = sys.argv[1]
    if modo == "resumen":
        return resumen(sys.argv[2:])
    res = correr_paddle() if modo == "paddle" else correr_legere(modo == "legere_legal")
    Path(sys.argv[2]).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(modo, "ok")


main()
