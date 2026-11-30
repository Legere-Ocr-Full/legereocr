"""Variantes de Markdown que mide ``medir.py``: una función ``(pagina, imagen) -> str`` por variante."""
from __future__ import annotations

import re

from legereocr.salidas.markdown import OpcionesMd, _texto_md, markdown_pagina


def _sin_vallas(md: str) -> str:
    lineas = [re.sub(r"[ \t]{2,}", " ", l).strip() for l in md.splitlines() if not l.strip().startswith("```")]
    return "\n".join(lineas)


def _render(pagina, op: OpcionesMd) -> str:
    """Markdown como lo mide el arnés: tablas en HTML, sin vallas, sin el escape de seguridad."""
    md = markdown_pagina(pagina, op)
    for tabla in getattr(pagina, "tablas", None) or []:
        try:
            en_pipes, en_html = tabla.markdown(), tabla.html()
        except Exception:  # noqa: BLE001
            continue
        if en_pipes and en_html and en_pipes in md:
            titulo = str((getattr(tabla, "verificacion", None) or {}).get("titulo") or "").strip()
            if titulo:      # el HTML ya trae el título como celda combinada: el párrafo que lo antecede sobra
                md = md.replace(f"{_texto_md(titulo)}\n\n{en_pipes}", en_pipes, 1)
            md = md.replace(en_pipes, en_html, 1)
    md = _sin_vallas(md)
    return md.replace("&lt;", "<").replace("&gt;", ">").replace("\[", "[").strip() + "\n"


def base(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd())


def parrafos(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True))


def margenes(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(sin_margenes=True))


def prosa(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(prosa_tabla=True))


def p_m(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, sin_margenes=True))


def p_m_prosa(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, sin_margenes=True, prosa_tabla=True))


def p_prosa(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True))


def p_prosa_folio(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True, sin_folios=True))


def p_prosa_tit(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True, titulos=True))


def p_prosa_ley(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True, leyendas=True))


def _con_hueco(valor, **kw):
    from legereocr.post import parrafos as pp
    anterior = pp.FRACCION_HUECO_PARRAFO
    pp.FRACCION_HUECO_PARRAFO = valor
    return anterior


def pp_hueco35(pagina, imagen: str) -> str:
    from legereocr.post import parrafos as pp
    a = _con_hueco(0.35)
    try:
        return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True))
    finally:
        pp.FRACCION_HUECO_PARRAFO = a


def pp_hueco80(pagina, imagen: str) -> str:
    from legereocr.post import parrafos as pp
    a = _con_hueco(0.80)
    try:
        return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True))
    finally:
        pp.FRACCION_HUECO_PARRAFO = a


def pp_sin_campos(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(parrafos=True, prosa_tabla=True, sin_campos=True))



# ---- Oráculos de diagnóstico (usan el GT; NO son candidatos): ¿cuánto del texto sobra por leer regiones sin texto? ----
_GT_CACHE: dict = {}


def _gt_pagina(imagen: str) -> dict:
    import json
    from analizar import BASE
    if not _GT_CACHE:
        for p in json.loads((BASE / "OmniDocBench.json").read_text(encoding="utf8")):
            _GT_CACHE[p["page_info"]["image_path"]] = p
    return _GT_CACHE[imagen]


def _sin_regiones(pagina, imagen: str, categorias: set[str]):
    """Copia de la página sin las líneas cuyo centro cae en una región del GT de esas categorías."""
    import copy
    gt = _gt_pagina(imagen)
    pi = gt["page_info"]
    fx, fy = pi["width"] / max(1, pagina.ancho), pi["height"] / max(1, pagina.alto)   # GT -> corregida
    cajas = []
    for d in gt["layout_dets"]:
        if d["category_type"] in categorias:
            xs, ys = d["poly"][0::2], d["poly"][1::2]
            cajas.append((min(xs) / fx, min(ys) / fy, max(xs) / fx, max(ys) / fy))

    def fuera(l):
        cx, cy = (l.caja[0] + l.caja[2]) / 2, (l.caja[1] + l.caja[3]) / 2
        return not any(a <= cx <= c and b <= cy <= e for a, b, c, e in cajas)

    copia = copy.copy(pagina)
    copia.lineas = [l for l in pagina.lineas if fuera(l)]
    copia.bloques, copia.campos = [], []
    return copia


def _base_op() -> OpcionesMd:
    return OpcionesMd(parrafos=True, prosa_tabla=True, titulos=True)


def or_figura(pagina, imagen: str) -> str:
    return _render(_sin_regiones(pagina, imagen, {"figure"}), _base_op())


def or_formula(pagina, imagen: str) -> str:
    return _render(_sin_regiones(pagina, imagen, {"equation_isolated"}), _base_op())


def or_tabla(pagina, imagen: str) -> str:
    return _render(_sin_regiones(pagina, imagen, {"table"}), _base_op())


def or_todo(pagina, imagen: str) -> str:
    return _render(_sin_regiones(pagina, imagen, {"figure", "equation_isolated", "table"}), _base_op())


def or_nada(pagina, imagen: str) -> str:
    """Control: la misma copia sin quitar nada (mide el efecto de recomputar los bloques)."""
    return _render(_sin_regiones(pagina, imagen, set()), _base_op())


def or_solo_texto(pagina, imagen: str) -> str:
    """Oráculo: solo las líneas cuyo centro cae en alguna región de texto o tabla del GT (un layout perfecto)."""
    import copy
    gt = _gt_pagina(imagen)
    pi = gt["page_info"]
    fx, fy = pi["width"] / max(1, pagina.ancho), pi["height"] / max(1, pagina.alto)
    txt = {"text_block", "title", "code_txt", "reference", "code_txt_caption", "figure_caption", "table_caption",
           "figure_footnote", "table_footnote", "equation_caption", "page_footnote", "header", "footer", "page_number",
           "code_algorithm", "code_algorithm_caption", "table", "text_mask"}
    cajas = [(min(d["poly"][0::2]) / fx, min(d["poly"][1::2]) / fy, max(d["poly"][0::2]) / fx, max(d["poly"][1::2]) / fy)
             for d in gt["layout_dets"] if d["category_type"] in txt]

    def dentro(l):
        cx, cy = (l.caja[0] + l.caja[2]) / 2, (l.caja[1] + l.caja[3]) / 2
        return any(a <= cx <= c and b <= cy <= e for a, b, c, e in cajas)

    copia = copy.copy(pagina)
    copia.lineas = [l for l in pagina.lineas if dentro(l)]
    copia.bloques, copia.campos = [], []
    return _render(copia, _base_op())


def or_bloques_gt(pagina, imagen: str) -> str:
    """Oráculo: un párrafo por región de texto del GT (en el orden del GT) con las líneas de Legere que caen dentro.

    Mide el techo de armar los párrafos con un layout perfecto, sin tocar la lectura de Legere.
    """
    gt = _gt_pagina(imagen)
    pi = gt["page_info"]
    fx, fy = pi["width"] / max(1, pagina.ancho), pi["height"] / max(1, pagina.alto)
    txt = {"text_block", "title", "code_txt", "reference", "code_txt_caption", "figure_caption", "table_caption",
           "figure_footnote", "table_footnote", "equation_caption", "page_footnote", "header", "footer", "page_number",
           "code_algorithm", "code_algorithm_caption", "text_mask"}
    regiones = sorted((d for d in gt["layout_dets"] if d["category_type"] in txt), key=lambda d: (d.get("order") is None, d.get("order") or 0))
    cajas = [(min(d["poly"][0::2]) / fx, min(d["poly"][1::2]) / fy, max(d["poly"][0::2]) / fx, max(d["poly"][1::2]) / fy)
             for d in regiones]
    cubos: list[list[str]] = [[] for _ in regiones]
    for l in pagina.lineas:
        cx, cy = (l.caja[0] + l.caja[2]) / 2, (l.caja[1] + l.caja[3]) / 2
        mejor, area_m = None, 1e30
        for i, (a, b, c, e) in enumerate(cajas):
            if a <= cx <= c and b <= cy <= e and (c - a) * (e - b) < area_m:
                mejor, area_m = i, (c - a) * (e - b)
        if mejor is not None:
            cubos[mejor].append(l.texto)
    return "\n\n".join(" ".join(c) for c in cubos if c) + "\n"


# ---- Párrafos por regiones del layout (PP-DocLayout_plus-L), como PP-StructureV3 ----
_REG_L: dict = {}
_NO_TEXTO = {"image", "formula", "table", "seal", "chart", "formula_number"}
_MARGEN_L = {"number", "header", "footer", "aside_text", "footnote"}


def _regiones_l(imagen: str):
    import json

    import cv2
    import numpy as np
    from analizar import BASE, RAIZ
    ruta = BASE / "cache_md" / "layout_l.json"
    if not _REG_L:
        if ruta.exists():
            _REG_L.update(json.loads(ruta.read_text(encoding="utf8")))
    if imagen not in _REG_L:
        from legereocr.tablas.detector import DetectorLayoutDETR
        if "_det" not in _REG_L:
            _REG_L["_det"] = DetectorLayoutDETR(RAIZ / "modelos" / "pp_doclayout_plus_l.onnx")
        img = cv2.imdecode(np.fromfile(str(BASE / "images" / imagen), dtype=np.uint8), cv2.IMREAD_COLOR)
        det = _REG_L.pop("_det")
        _REG_L[imagen] = {"ancho": img.shape[1], "alto": img.shape[0],
                          "r": [[r.clase, r.confianza, *r.caja] for r in det.regiones(img)]}
        _REG_L["_det"] = det
        ruta.write_text(json.dumps({k: v for k, v in _REG_L.items() if k != "_det"}), encoding="utf8")
    return _REG_L[imagen]


def _bloques_l(pagina, imagen: str, sin_margen: bool) -> str:
    e = _regiones_l(imagen)
    fx, fy = pagina.ancho / e["ancho"], pagina.alto / e["alto"]
    cajas = [(c, x0 * fx, y0 * fy, x1 * fx, y1 * fy) for c, _s, x0, y0, x1, y1 in e["r"]]
    cubos: dict[int, list[str]] = {}
    for l in pagina.lineas:
        cx, cy = (l.caja[0] + l.caja[2]) / 2, (l.caja[1] + l.caja[3]) / 2
        mejor, area_m = None, 1e30
        for i, (c, a, b, d, f) in enumerate(cajas):
            if a <= cx <= d and b <= cy <= f and (d - a) * (f - b) < area_m:
                mejor, area_m = i, (d - a) * (f - b)
        if mejor is not None:
            cubos.setdefault(mejor, []).append(l.texto)
    partes = []
    for i, textos in cubos.items():
        clase = cajas[i][0]
        if clase in _NO_TEXTO or (sin_margen and clase in _MARGEN_L):
            continue
        partes.append(" ".join(textos))
    return "\n\n".join(partes) + "\n"


def bloques_l(pagina, imagen: str) -> str:
    return _bloques_l(pagina, imagen, False)


def bloques_l_sin_margen(pagina, imagen: str) -> str:
    return _bloques_l(pagina, imagen, True)


# ---- Párrafos por regiones de PP-DocLayoutV3 (producto: salidas/md_regiones.py; cache con LEGERE_MD_CACHE=_v3) ----
from legereocr.salidas.md_regiones import ConfigRegiones  # noqa: E402


def _reg(**kw):
    def variante(pagina, imagen: str) -> str:
        return _render(pagina, OpcionesMd(regiones=ConfigRegiones(**kw)))
    return variante


reg_base = _reg()
reg_sin_huerfanas = _reg(huerfanas="descartar")
reg_sin_tabla = _reg(tabla_texto="descartar")
reg_sin_margen = _reg(margen="descartar")
reg_orden_v3 = _reg(orden="v3")
reg_sin_partir = _reg(partir=False)
reg_con_grafico = _reg(grafico="conservar")
reg_con_formula = _reg(formula="conservar")
reg_tipo_bloques_l = _reg(huerfanas="descartar", tabla_texto="descartar")
reg_tipo_bloques_l_v3 = _reg(huerfanas="descartar", tabla_texto="descartar", orden="v3")
reg_orden_auto = _reg(orden="auto")
reg_orden_v3_sin_partir = _reg(orden="v3", partir=False)
reg_inline_texto = _reg(inline="texto")


# ---- Origen de la estructura (¿regiones de V3 sin tablas?): sobre el caché LEGERE_MD_CACHE=_v3 ----
import copy  # noqa: E402


def _con(pagina, *, tablas: bool, regiones: bool):
    p = copy.copy(pagina)
    p.tablas = list(getattr(pagina, "tablas", None) or []) if tablas else []
    if regiones:
        p.regiones = getattr(pagina, "regiones", None)
    else:
        p.regiones = None
    return p


def est_nada(pagina, imagen: str) -> str:
    """Sin tablas ni regiones: lo que da ``legere markdown`` hoy sin ``--tablas``."""
    return _render(_con(pagina, tablas=False, regiones=False), OpcionesMd())


def est_solo_reg(pagina, imagen: str) -> str:
    """Regiones de V3 sin tablas: lo que costaría V3 en markdown/estructura sin ``--tablas``."""
    return _render(_con(pagina, tablas=False, regiones=True), OpcionesMd())


def est_solo_tablas(pagina, imagen: str) -> str:
    """Tablas sin regiones (el Markdown anterior al 18-oct)."""
    return _render(_con(pagina, tablas=True, regiones=False), OpcionesMd())


def est_todo(pagina, imagen: str) -> str:
    """Tablas + regiones de V3 (el defecto actual con ``--tablas``)."""
    return _render(_con(pagina, tablas=True, regiones=True), OpcionesMd())


# ---- Auditoría de integridad (oct-2026): el comportamiento previo a inline="texto", para repetir las cifras de entonces ----
reg_inline_region = _reg(inline="region")


def est_solo_reg_region(pagina, imagen: str) -> str:
    """``est_solo_reg`` con el recuadro ``inline_formula`` capturando su línea (defecto anterior a una revisión previa)."""
    return _render(_con(pagina, tablas=False, regiones=True), OpcionesMd(regiones=ConfigRegiones(inline="region")))


# ---- Texto de gráficas (ítem 20): sin campos «**124:** …» en regiones image/chart/seal ----
graf_campos = _reg(figura="campos")
graf_texto = _reg(figura="texto")
graf_etiquetas = _reg(figura="etiquetas")
graf_descartar = _reg(grafico="descartar")
graf_rotulo = _reg(figura="rotulo")


# ---- brecha frente a los VLM (benchmark/markdown/RESULTADOS-brecha-omnidoc-oct23.md) ----
def _reordenada(pagina):
    """Copia de la página con las líneas reordenadas por las regiones ya entregadas (``orden_red.reordenar_pagina``)."""
    import copy
    from legereocr.post.orden_red import reordenar_pagina
    p = copy.copy(pagina)
    p.lineas = list(pagina.lineas)
    p.diagnostico = dict(pagina.diagnostico)
    reordenar_pagina(p, "auto")
    return p


def reg_base_reord(pagina, imagen: str) -> str:
    return _render(_reordenada(pagina), OpcionesMd(regiones=ConfigRegiones()))


def reg_sin_marginales(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(sin_marginales=True))


def reg_sin_figuras(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(sin_figuras=True))


def reg_sin_marginales_figuras(pagina, imagen: str) -> str:
    return _render(pagina, OpcionesMd(sin_marginales=True, sin_figuras=True))


# ---- Subtítulos que la red no marcó y títulos falsos de la geometría (G5, oct-2026) ----
# «previo» = el Markdown anterior a G5 (sin promoción por numeración ni por línea aislada, niveles viejos, geometría sin filtro).
_PREVIO = dict(subtitulos="off", sub_aisladas=False, sub_niveles=False, sub_antetitulo=0, sub_estilo="off")


def _previo(*, regiones: bool):
    def variante(pagina, imagen: str) -> str:
        return _render(_con(pagina, tablas=True, regiones=regiones),
                       OpcionesMd(regiones=ConfigRegiones(**_PREVIO), titulo_geo_min=0.0))
    return variante


previo_reg = _previo(regiones=True)
previo_geo = _previo(regiones=False)


def _sub(*, regiones: bool = True, geo_min: float = 0.9, **kw):
    def variante(pagina, imagen: str) -> str:
        return _render(_con(pagina, tablas=True, regiones=regiones),
                       OpcionesMd(regiones=ConfigRegiones(**{**_PREVIO, **kw}), titulo_geo_min=geo_min))
    return variante


sub_h1 = _sub(subtitulos="cualquiera", sub_niveles=True)                                  # numeración decimal «2.9. Titulo»
sub_h1_entero = _sub(subtitulos="cualquiera", sub_familias="entero", sub_niveles=True)    # + «3. Titulo» (refutada: solo suma falsos)
sub_h12e = _sub(subtitulos="cualquiera", sub_aisladas=True, sub_alto=1.1, sub_corta=0.7, sub_estricta=True, sub_niveles=True)
geo_h12e = _sub(regiones=False, subtitulos="cualquiera", sub_aisladas=True, sub_alto=1.1, sub_corta=0.7, sub_estricta=True, sub_niveles=True)
geo_solo_filtro = _sub(regiones=False)                                                    # solo quitar los falsos títulos por altura


# ---- Títulos por estilo (negrita/cursiva), oct-2026: parten del defecto y añaden ``estilos`` desde estilos_cache.py ----
def _estilo(*, regiones: bool = True, **kw):
    def variante(pagina, imagen: str) -> str:
        import estilos_cache
        e = estilos_cache.cargar(imagen)
        return _render(_con(pagina, tablas=True, regiones=regiones),
                       OpcionesMd(regiones=ConfigRegiones(**kw), estilos=(e or {}).get("estilos")))
    return variante


def _sin_estilo(*, regiones: bool = True, **kw):
    def variante(pagina, imagen: str) -> str:
        return _render(_con(pagina, tablas=True, regiones=regiones), OpcionesMd(regiones=ConfigRegiones(**kw)))
    return variante


_HEAD = dict(sub_aisladas=False, sub_antetitulo=0, sub_estilo="off")   # el Markdown anterior (antes de esta rama)
head_reg = _sin_estilo(**_HEAD)
head_geo = _sin_estilo(regiones=False, **_HEAD)
est_s_base = _estilo()
est_s_geo = _estilo(regiones=False)
est_s_neg = _estilo(sub_estilo_cursiva=False)
est_s_neg_geo = _estilo(regiones=False, sub_estilo_cursiva=False)
est_s_prim = _estilo(sub_estilo_extremo="primera")
est_s_solo1 = _estilo(sub_estilo_extremo="off")
est_s_f90 = _estilo(sub_estilo_frac=0.9)
est_s_f75 = _estilo(sub_estilo_frac=0.75)
est_s_p8 = _estilo(sub_estilo_palabras=8)
est_s_p20 = _estilo(sub_estilo_palabras=20)
est_s_l1 = _estilo(sub_estilo_lineas=1)
est_s_l2 = _estilo(sub_estilo_lineas=2)
est_s_aisl = _estilo(sub_aisladas=True)
est_s_aisl13 = _estilo(sub_aisladas=True, sub_alto=1.3)
est_s_aisl_nocorta = _estilo(sub_aisladas=True, sub_corta=1.0)
head_aisl = _sin_estilo(sub_aisladas=True, sub_antetitulo=0)
est_s_rel12 = _estilo(sub_aisladas=True, sub_rel=1.2)
est_s_rel15 = _estilo(sub_aisladas=True, sub_rel=1.5)
est_s_rel11 = _estilo(sub_aisladas=True, sub_rel=1.1)
est_s_ant3 = _estilo(sub_aisladas=True, sub_antetitulo=3)
est_s_ant5 = _estilo(sub_aisladas=True, sub_antetitulo=5)
_NUEVO = dict(sub_aisladas=True, sub_antetitulo=3)
est_n_reg = _estilo(**_NUEVO)
est_n_geo = _estilo(regiones=False, **_NUEVO)
nue_n_reg = _sin_estilo(**_NUEVO)
nue_n_geo = _sin_estilo(regiones=False, **_NUEVO)


# Defecto de la rama: con estilos (``est_def_*``) y sin ellos (``sin_est_*``)
est_def_reg = _estilo()
est_def_geo = _estilo(regiones=False)
sin_est_reg = _sin_estilo()
sin_est_geo = _sin_estilo(regiones=False)

# barrido del estilo sobre el defecto
est_x_neg = _estilo(sub_estilo_cursiva=False)
est_x_l1 = _estilo(sub_estilo_lineas=1)
est_x_l2 = _estilo(sub_estilo_lineas=2)
est_x_p8 = _estilo(sub_estilo_palabras=8)
est_x_ext0 = _estilo(sub_estilo_extremo="off")
est_x_prim = _estilo(sub_estilo_extremo="primera")
est_x_neg_l2 = _estilo(sub_estilo_cursiva=False, sub_estilo_lineas=2)


# ---- Listas: numeración consecutiva y viñetas tipográficas (roturas del banco de techo) ----
def _listas(modo: str):
    def variante(pagina, imagen: str) -> str:
        return _render(_con(pagina, tablas=True, regiones=True), OpcionesMd(listas=modo))
    return variante


lis_off = _listas("off")
lis_num = _listas("num")
lis_vin = _listas("vin")
lis_todo = _listas("todo")


# ---- Antes / después de la rama (títulos por estilo + listas) para texto, orden y TEDS ----
def antes_md(pagina, imagen: str) -> str:
    """El Markdown de fed56e4: sin antetítulos, línea aislada ni estilo, listas sueltas."""
    return _render(_con(pagina, tablas=True, regiones=True),
                   OpcionesMd(regiones=ConfigRegiones(**_HEAD), listas="off"))


def despues_md(pagina, imagen: str) -> str:
    """El defecto de la rama con la negrita medida (``estilos_cache.py``)."""
    import estilos_cache
    e = estilos_cache.cargar(imagen)
    return _render(_con(pagina, tablas=True, regiones=True), OpcionesMd(estilos=(e or {}).get("estilos")))


def despues_md_sin_estilos(pagina, imagen: str) -> str:
    return _render(_con(pagina, tablas=True, regiones=True), OpcionesMd())
est_def_nolista_reg = _estilo(sub_estilo_lista=0)
est_def_nolista_geo = _estilo(regiones=False, sub_estilo_lista=0)


def est_todo_sinfrases(pagina, imagen: str) -> str:
    """``est_todo`` con el comportamiento anterior a ``frases`` (la frase de formulario partida en campos)."""
    return _render(_con(pagina, tablas=True, regiones=True), OpcionesMd(frases=False))
