"""Genera ``docs/INVENTARIO.md``: el inventario COMPLETO de lo que expone Legere, leído del código.

Cuatro listas, todas sacadas del código y de ``pyproject.toml`` (nada a mano):

1. variables de entorno ``LEGERE_*`` (las que lee ``legereocr/``): defecto, módulo y una línea de explicación;
2. comandos de la CLI, recorriendo el argparse de ``legereocr.cli.construir_parser``;
3. API pública: ``legereocr.__all__``, ``legereocr.salidas.__all__`` y los métodos de ``Legere``, con su par en
   inglés de ``legereocr/_ingles.py``;
4. servicio HTTP, herramientas MCP, programas instalados y extras de ``pyproject.toml``.

Uso (desde la raíz del repo)::

    python scripts/inventario.py              # reescribe docs/INVENTARIO.md
    python scripts/inventario.py --comprobar  # sale con 1 si el archivo no está al día (y muestra la diferencia)

La salida es determinista (sin fechas ni rutas del equipo). Lo consume ``tests/test_inventario.py``.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import inspect
import io
import re
import sys
import tokenize
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "docs" / "INVENTARIO.md"
PAQUETE = RAIZ / "legereocr"
DOC_CONFIG = RAIZ / "docs" / "CONFIGURACION.md"
RE_VAR = re.compile(r"^LEGERE_[A-Z0-9_]+$")
SIN_EXPLICACION = "**SIN EXPLICACIÓN**"
MAX_EXPL = 170


# ----------------------------------------------------------------------------------------------------- utilidades
def _celda(texto: object) -> str:
    """Texto de una sola línea y sin barras verticales, apto para una celda de tabla Markdown."""
    t = " ".join(str(texto).split()).replace("|", "\\|")
    return t


def _recortar(texto: str, tope: int = MAX_EXPL) -> str:
    t = " ".join(texto.replace("``", "`").split())
    t = re.sub(r"^[-=_#*\s]{3,}", "", t)
    if len(t) <= tope:
        return t
    corte = t.rfind(" ", 0, tope - 1)
    return t[: corte if corte > tope // 2 else tope - 1].rstrip(" ,;:(") + "…"


def _limpiar_rutas(texto: str) -> str:
    """Nada de rutas del equipo en el inventario."""
    t = str(texto)
    for variante in {str(RAIZ), RAIZ.as_posix()}:
        t = t.replace(variante, ".")
    return t


def _tabla(cabecera: list[str], filas: list[list[object]]) -> list[str]:
    salida = ["| " + " | ".join(cabecera) + " |", "|" + "|".join("---" for _ in cabecera) + "|"]
    for fila in filas:
        salida.append("| " + " | ".join(_celda(c) for c in fila) + " |")
    return salida


def _modulo_de(ruta: Path) -> str:
    partes = list(ruta.relative_to(RAIZ).with_suffix("").parts)
    if partes[-1] == "__init__":
        partes.pop()
    return ".".join(partes)


# ------------------------------------------------------------------------------------- 1. variables LEGERE_*
class _Uso:
    """Una aparición de ``"LEGERE_X"`` como cadena exacta en el código (no en docstrings)."""

    def __init__(self, modulo: str, linea: int, defecto: str | None, modo: str, explicacion: tuple[int, str] | None):
        self.modulo, self.linea, self.defecto, self.modo, self.explicacion = modulo, linea, defecto, modo, explicacion


def _comentarios(fuente: str) -> dict[int, str]:
    """Línea -> texto del comentario (sin la almohadilla) para todo comentario del archivo."""
    salida: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(fuente).readline):
            if tok.type == tokenize.COMMENT:
                salida[tok.start[0]] = tok.string.lstrip("#").strip()
    except (tokenize.TokenError, IndentationError):
        pass
    return salida


def _docstring_de(nodo: ast.AST) -> ast.Constant | None:
    cuerpo = getattr(nodo, "body", None)
    if cuerpo and isinstance(cuerpo[0], ast.Expr) and isinstance(cuerpo[0].value, ast.Constant) \
            and isinstance(cuerpo[0].value.value, str):
        return cuerpo[0].value
    return None


def _frase_con(texto: str, var: str) -> str | None:
    """Del docstring, el párrafo (recortado) que menciona la variable; ``None`` si no la menciona."""
    if var not in texto:
        return None
    for parrafo in re.split(r"\n\s*\n", texto):
        if var in parrafo:
            plano = " ".join(parrafo.split())
            i = plano.find(var)
            # arranca en la frase donde aparece
            ini = max(plano.rfind(". ", 0, i) + 2, 0) if ". " in plano[:i] else 0
            return plano[ini:]
    return None


def _explicacion(var: str, nodo: ast.AST, padres: dict[ast.AST, ast.AST], comentarios: dict[int, str],
                 lineas_fuente: list[str], doc_modulo: str) -> tuple[int, str] | None:
    """Explicación cercana: (rango, texto). Rango 0 = menciona la variable (comentario o docstring); 1 = bloque de
    comentarios justo encima de la sentencia."""
    linea = nodo.lineno
    # comentario en la misma línea o en el bloque contiguo encima de la sentencia que la contiene
    sentencia = nodo
    while sentencia in padres and not isinstance(sentencia, ast.stmt):
        sentencia = padres[sentencia]
    ini = getattr(sentencia, "lineno", linea)
    bloque: list[str] = []
    n = ini - 1
    while n in comentarios and lineas_fuente[n - 1].lstrip().startswith("#"):
        bloque.insert(0, comentarios[n])
        n -= 1
    propio = comentarios.get(linea)
    for texto in ([propio] if propio else []) + [" ".join(bloque)] if (propio or bloque) else []:
        if texto and var in texto:
            return 0, texto
    # comentarios contiguos DESPUÉS de la sentencia que menciona la variable no se usan: ambiguo
    # docstrings de la función/clase/módulo que la contiene
    actual: ast.AST | None = nodo
    while actual is not None:
        if isinstance(actual, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ds = _docstring_de(actual)
            if ds is not None:
                f = _frase_con(inspect.cleandoc(ds.value), var)
                if f:
                    return 0, f
        actual = padres.get(actual)
    if doc_modulo:
        f = _frase_con(doc_modulo, var)
        if f:
            return 0, f
    if propio:
        return 1, propio
    if bloque:
        return 1, " ".join(bloque)
    return None


def _literal(valor: object) -> str | None:
    if valor == "" or valor is None:
        return None
    return str(valor)


def _defecto_de_llamada(llamada: ast.Call, indice: int) -> tuple[str | None, str]:
    """(defecto literal o ``None``, modo) de una llamada que recibe el nombre de la variable como argumento."""
    nombre = ast.unparse(llamada.func)
    if nombre.endswith("environ.get") or nombre.endswith("getenv"):
        modo = "lee"
    else:
        modo = "ayudante"
    if len(llamada.args) > indice + 1:
        valor = llamada.args[indice + 1]
        if isinstance(valor, ast.Constant):
            return _literal(valor.value), modo
        return ast.unparse(valor), modo
    for kw in llamada.keywords:
        if kw.arg in ("default", "defecto") and isinstance(kw.value, ast.Constant):
            return _literal(kw.value.value), modo
    return None, modo


def _usos_de_variables() -> dict[str, list[_Uso]]:
    usos: dict[str, list[_Uso]] = {}
    for ruta in sorted(PAQUETE.rglob("*.py"), key=lambda p: p.as_posix()):
        fuente = ruta.read_text(encoding="utf-8")
        if "LEGERE_" not in fuente:
            continue
        arbol = ast.parse(fuente)
        padres = {hijo: nodo for nodo in ast.walk(arbol) for hijo in ast.iter_child_nodes(nodo)}
        comentarios = _comentarios(fuente)
        lineas = fuente.splitlines()
        ds_mod = _docstring_de(arbol)
        doc_modulo = inspect.cleandoc(ds_mod.value) if ds_mod is not None else ""
        modulo = _modulo_de(ruta)
        docstrings = {id(d) for d in (_docstring_de(n) for n in ast.walk(arbol)
                                      if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
                      if d is not None}
        for nodo in ast.walk(arbol):
            if not (isinstance(nodo, ast.Constant) and isinstance(nodo.value, str)
                    and RE_VAR.match(nodo.value) and id(nodo) not in docstrings):
                continue
            padre = padres.get(nodo)
            defecto, modo = None, "referencia"
            if isinstance(padre, ast.Call) and nodo in padre.args:
                defecto, modo = _defecto_de_llamada(padre, padre.args.index(nodo))
            elif isinstance(padre, ast.Subscript) and isinstance(getattr(padre, "ctx", None), ast.Store):
                modo = "escribe"
            elif isinstance(padre, ast.Subscript):
                modo = "lee"
            elif isinstance(padre, ast.Compare):
                modo = "lee"
            usos.setdefault(nodo.value, []).append(
                _Uso(modulo, nodo.lineno, defecto, modo,
                     _explicacion(nodo.value, nodo, padres, comentarios, lineas, doc_modulo)))
    return usos


def _doc_configuracion() -> dict[str, tuple[str, str]]:
    """Variable -> (defecto, explicación) de las filas de ``docs/CONFIGURACION.md`` (solo como respaldo)."""
    salida: dict[str, tuple[str, str]] = {}
    if not DOC_CONFIG.exists():
        return salida
    col_def, col_exp = 2, 3
    for linea in DOC_CONFIG.read_text(encoding="utf-8").splitlines():
        if linea.startswith("| Variable"):
            cab = [c.strip().lower() for c in linea.strip().strip("|").split("|")]
            col_def = next((i for i, c in enumerate(cab) if c.startswith("default")), 2)
            col_exp = col_def + 1
            continue
        if not linea.startswith("| `LEGERE_"):
            continue
        celdas = [c.strip() for c in re.split(r"(?<!\\)\|", linea.strip().strip("|"))]
        m = re.match(r"`(LEGERE_[A-Z0-9_]+)`", celdas[0])
        if m and len(celdas) > col_exp:
            salida.setdefault(m.group(1), (celdas[col_def].strip("`"), celdas[col_exp]))
    return salida


def variables() -> list[dict]:
    """Una entrada por variable, ordenada por nombre."""
    usos = _usos_de_variables()
    doc = _doc_configuracion()
    filas = []
    for var in sorted(usos):
        lista = usos[var]
        modulos = sorted({u.modulo for u in lista})
        defecto = next((u.defecto for u in lista if u.defecto is not None), None)
        origen_def = "código"
        if defecto is None and var in doc and doc[var][0]:
            defecto, origen_def = doc[var][0], "doc"
        candidatas = sorted((u.explicacion for u in lista if u.explicacion), key=lambda e: e[0])
        explicacion, origen_exp = (candidatas[0][1], "código") if candidatas else (None, "")
        if explicacion is None and var in doc and doc[var][1]:
            explicacion, origen_exp = doc[var][1], "doc"
        modos = {u.modo for u in lista}
        filas.append({
            "nombre": var, "modulos": modulos, "defecto": defecto, "origen_def": origen_def,
            "explicacion": explicacion, "origen_exp": origen_exp,
            "solo_escribe": modos == {"escribe"}, "doc": var in doc,
        })
    return filas


# --------------------------------------------------------------------------------------------- 2. CLI
def _recorrer_parser(parser: argparse.ArgumentParser, nombre: str, salida: list[dict], alias: list[str]) -> None:
    opciones, posicionales, hijos = [], [], []
    for a in parser._actions:
        if isinstance(a, argparse._HelpAction):
            continue
        if isinstance(a, argparse._SubParsersAction):
            vistos: dict[int, list[str]] = {}
            for n, p in a.choices.items():
                vistos.setdefault(id(p), []).append(n)
            for ident, nombres in vistos.items():
                hijos.append((a.choices[nombres[0]], nombres))
            continue
        ayuda = a.help if a.help not in (None, argparse.SUPPRESS) else ""
        try:
            ayuda = ayuda % {**vars(a), "default": a.default, "prog": parser.prog}
        except (KeyError, ValueError, TypeError):
            pass
        defecto = "" if a.default in (None, argparse.SUPPRESS) else a.default
        extra = ""
        if a.choices:
            extra = "{" + ",".join(str(c) for c in a.choices) + "}"
        elif a.metavar:
            extra = str(a.metavar if not isinstance(a.metavar, tuple) else " ".join(a.metavar))
        elif a.nargs != 0 and a.option_strings:
            extra = (a.dest or "").upper()
        reg = {"opcion": "/".join(a.option_strings) if a.option_strings else a.dest,
               "valor": extra, "defecto": defecto, "ayuda": ayuda}
        (opciones if a.option_strings else posicionales).append(reg)
    salida.append({"nombre": nombre, "alias": alias, "ayuda": (parser.description or "").strip(),
                   "posicionales": posicionales, "opciones": opciones})
    for p, nombres in hijos:
        _recorrer_parser(p, f"{nombre} {nombres[0]}", salida, nombres[1:])


def comandos_cli() -> list[dict]:
    from legereocr.cli import construir_parser

    parser = construir_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    ayudas = {ac.dest: (ac.help or "") for ac in sub._choices_actions}
    vistos: dict[int, list[str]] = {}
    for n, p in sub.choices.items():
        vistos.setdefault(id(p), []).append(n)
    salida: list[dict] = []
    for nombres in vistos.values():
        p = sub.choices[nombres[0]]
        antes = len(salida)
        _recorrer_parser(p, nombres[0], salida, nombres[1:])
        salida[antes]["resumen"] = next((ayudas[n] for n in nombres if ayudas.get(n)), "") \
            or salida[antes]["ayuda"]
    return sorted(salida, key=lambda c: c["nombre"])


# ----------------------------------------------------------------------------------------- 3. API pública
def _tipo_simbolo(obj: object) -> str:
    if inspect.isclass(obj):
        return "excepción" if issubclass(obj, BaseException) else "clase"
    if inspect.ismodule(obj):
        return "módulo"
    if callable(obj):
        return "función"
    return "constante"


def _pares(*tablas: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    es_en: dict[str, str] = {}
    for t in tablas:
        es_en.update(t)
    return es_en, {en: es for es, en in es_en.items() if es != en}


def _filas_pares(nombres: list[str], tabla: dict[str, str]) -> list[list[object]]:
    es_en, en_es = _pares(tabla)
    filas, vistos = [], set()
    for n in nombres:
        es = en_es.get(n, n)
        if es in vistos:
            continue
        vistos.add(es)
        en = es_en.get(es)
        filas.append((es, en))
    return filas


def api_publica() -> dict:
    import legereocr
    import legereocr.salidas as salidas
    from legereocr import _ingles

    raiz = list(legereocr.__all__)
    top_filas = []
    for es, en in _filas_pares(raiz, {**_ingles.CLASES, **_ingles.EXCEPCIONES}):
        obj = getattr(legereocr, es, None) or (getattr(legereocr, en, None) if en else None)
        pareja = en if en else "— (mismo nombre)"
        top_filas.append([f"`{es}`", f"`{en}`" if en else pareja, _tipo_simbolo(obj) if obj is not None else "—"])
    # el par inglés puede estar en __all__ por separado: comprobar que existe
    sal_filas = []
    for es, en in _filas_pares(list(salidas.__all__), _ingles.SALIDAS):
        obj = getattr(salidas, es, None)
        sal_filas.append([f"`{es}`", f"`{en}`" if en and en != es else "— (mismo nombre)",
                          _tipo_simbolo(obj) if obj is not None else "—"])
    es_en, en_es = _pares(_ingles.METODOS)
    publicos = [n for n in dir(legereocr.Legere) if not n.startswith("_")]
    met_filas, vistos = [], set()
    for n in sorted(en_es.get(n, n) for n in publicos):
        es = n
        if es in vistos:
            continue
        vistos.add(es)
        atributo = inspect.getattr_static(legereocr.Legere, es, None)
        tipo = "propiedad" if isinstance(atributo, property) else "método"
        en = es_en.get(es)
        met_filas.append([f"`{es}`", f"`{en}`" if en and en != es else "— (mismo nombre)", tipo])
    return {"raiz": top_filas, "salidas": sal_filas, "metodos": met_filas,
            "n_nombres": len(set(raiz)) + len(set(salidas.__all__))}


# --------------------------------------------------------------------------------- 4. servicio, MCP, extras
def rutas_http() -> list[list[object]]:
    texto = (PAQUETE / "servicio" / "app.py").read_text(encoding="utf-8")
    filas = []
    patron = re.compile(r'\("(/[^"]*)",\s*"(/[^"]*)",\s*(\w+),\s*\["(\w+)"\]\)')
    for es, en, manejador, metodo in patron.findall(texto):
        filas.append([metodo, f"`{es.replace(':str', '')}`", f"`{en.replace(':str', '')}`", manejador])
    return filas


def herramientas_mcp() -> list[list[object]]:
    from legereocr._ingles import MCP_HERRAMIENTAS
    from legereocr.servicio import mcp_stdio

    filas = []
    for h in mcp_stdio.HERRAMIENTAS:
        props = h["inputSchema"]["properties"]
        req = set(h["inputSchema"].get("required", []))
        args = ", ".join(f"`{p}`{'*' if p in req else ''}" for p in props)
        filas.append([f"`{h['name']}`", f"`{MCP_HERRAMIENTAS.get(h['name'], h['name'])}`", args, h["description"]])
    return filas


def programas_y_extras() -> tuple[list[list[object]], list[list[object]]]:
    try:
        import tomllib
    except ModuleNotFoundError:   # Python 3.10: el mismo analizador, paquete aparte (lo trae pytest)
        import tomli as tomllib

    texto = (RAIZ / "pyproject.toml").read_text(encoding="utf-8")
    datos = tomllib.loads(texto)
    programas = [[f"`{n}`", f"`{v}`"] for n, v in sorted(datos["project"].get("scripts", {}).items())]
    extras = datos["project"].get("optional-dependencies", {})
    comentarios: dict[str, str] = {}
    bloque: list[str] = []
    en_extras = False
    for linea in texto.splitlines():
        if linea.startswith("["):
            en_extras = linea.strip() == "[project.optional-dependencies]"
            bloque = []
            continue
        if not en_extras:
            continue
        if linea.startswith("#"):
            bloque.append(linea.lstrip("#").strip())
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*=\s*\[", linea)
        if m:
            comentarios[m.group(1)] = " ".join(bloque)
            bloque = []
        elif not linea.strip():
            bloque = []
    filas = []
    for nombre in sorted(extras):
        deps = ", ".join(re.split(r"[<>=!~; \[]", d, maxsplit=1)[0] for d in extras[nombre])
        filas.append([f"`{nombre}`", deps, _recortar(comentarios.get(nombre, ""), 320) or "—"])
    return programas, filas


# --------------------------------------------------------------------------------------------- documento
def generar() -> str:
    import legereocr

    vs = variables()
    cli = comandos_cli()
    api = api_publica()
    http = rutas_http()
    mcp = herramientas_mcp()
    programas, extras = programas_y_extras()

    n_comandos = len(cli)
    n_opciones = sum(len(c["opciones"]) for c in cli)
    sin_codigo = [v for v in vs if v["origen_exp"] != "código"]
    sin_nada = [v for v in vs if not v["explicacion"]]

    o: list[str] = []
    o += ["# Inventario de LegereOCR (generado del código)", "",
          "> GENERADO por `scripts/inventario.py`: no se edita a mano. Para regenerarlo: "
          "`python scripts/inventario.py`; `--comprobar` dice si está al día "
          "(`tests/test_inventario.py` lo exige).", "",
          f"Versión del paquete: `{legereocr.__version__}`. Resumen: {len(vs)} variables `LEGERE_*`, "
          f"{n_comandos} comandos de la CLI ({n_opciones} opciones en total), {api['n_nombres']} nombres públicos "
          f"en `legereocr` y `legereocr.salidas` (más {len(api['metodos'])} miembros de `Legere`), "
          f"{len(http)} rutas HTTP, {len(mcp)} herramientas MCP y {len(extras)} extras.", ""]

    # 1
    o += ["## 1. Variables de entorno `LEGERE_*`", "",
          "Todas las cadenas `\"LEGERE_…\"` que aparecen en el código de `legereocr/` (fuera de docstrings), con el defecto "
          "de la llamada que la lee (`†` = no hay literal en la llamada y se toma de `docs/CONFIGURACION.md`; `—` = sin "
          "valor: la variable apaga, activa o se ignora si falta) y una línea sacada del comentario o docstring más "
          "cercano (`(doc)` = no hay explicación en el código y se toma de `docs/CONFIGURACION.md`). Referencia de uso y "
          "ejemplos: [CONFIGURACION.md](CONFIGURACION.md).", ""]
    filas = []
    for v in vs:
        defecto = v["defecto"]
        if defecto is None:
            d = "—"
        else:
            d = _recortar(_limpiar_rutas(defecto).replace("`", ""), 28 if v["origen_def"] == "doc" else 40)
            d = f"`{d}`" + (" †" if v["origen_def"] == "doc" else "")
        if v["explicacion"]:
            e = _recortar(_limpiar_rutas(v["explicacion"]))
            if v["origen_exp"] == "doc":
                e = "(doc) " + e
        else:
            e = SIN_EXPLICACION
        mods = [m.removeprefix("legereocr.") or "legereocr" for m in v["modulos"]]
        m = ", ".join(f"`{x}`" for x in mods[:3]) + (f" +{len(mods) - 3}" if len(mods) > 3 else "")
        nota = " (solo la escribe)" if v["solo_escribe"] else ""
        filas.append([f"`{v['nombre']}`", d, m + nota, e])
    o += _tabla(["Variable", "Defecto", "Módulo", "Explicación"], filas)
    o += ["", f"Sin explicación en el código (solo la tiene `docs/CONFIGURACION.md`): {len(sin_codigo) - len(sin_nada)}. "
          f"Sin ninguna explicación: {len(sin_nada)}.", ""]
    if sin_codigo:
        o += ["Variables sin comentario ni docstring que las explique en el código (a documentar ahí):", ""]
        o += [f"- `{v['nombre']}`" + (f" ({SIN_EXPLICACION})" if not v["explicacion"] else "") for v in sin_codigo]
        o += [""]

    # 2
    o += ["## 2. Comandos de la CLI (`legere`)", "",
          "Recorrido del argparse de `legereocr.cli.construir_parser`. Cada subcomando tiene nombre inglés y alias "
          "español; cada opción larga lleva sus dos nombres separados por `/`.", ""]
    o += _tabla(["Comando", "Alias", "Opciones", "Resumen"],
                [[f"`{c['nombre']}`", ", ".join(f"`{a}`" for a in c["alias"]) or "—", len(c["opciones"]),
                  _recortar(c["resumen"] or c["ayuda"], 140)] for c in cli])
    o += [""]
    for c in cli:
        o += [f"### `legere {c['nombre']}`", ""]
        if c["ayuda"] and c["ayuda"] != c["resumen"]:
            o += [_recortar(c["ayuda"], 400), ""]
        pos = [[f"`{p['opcion']}`", _recortar(_limpiar_rutas(p["ayuda"]), 140)] for p in c["posicionales"]]
        if pos:
            o += _tabla(["Argumento", "Ayuda"], pos) + [""]
        if c["opciones"]:
            o += _tabla(["Opción", "Valor", "Defecto", "Ayuda"],
                        [[f"`{p['opcion']}`", f"`{p['valor']}`" if p["valor"] else "",
                          f"`{_recortar(_limpiar_rutas(p['defecto']), 30)}`" if p["defecto"] != "" else "",
                          _recortar(_limpiar_rutas(p["ayuda"]), 150)] for p in c["opciones"]]) + [""]

    # 3
    o += ["## 3. API pública", "", "Cada nombre español tiene su par inglés (`legereocr/_ingles.py`); los españoles "
          "no se retiran.", "", "### 3.1 `legereocr` (`__all__`)", ""]
    o += _tabla(["Español", "Inglés", "Tipo"], api["raiz"]) + ["", "### 3.2 `legereocr.salidas` (`__all__`)", ""]
    o += _tabla(["Español", "Inglés", "Tipo"], api["salidas"]) + ["", "### 3.3 Miembros públicos de `Legere`", ""]
    o += _tabla(["Español", "Inglés", "Tipo"], api["metodos"]) + [""]

    # 4
    o += ["## 4. Servicio HTTP, MCP, programas y extras", "", "### 4.1 Servicio HTTP (`legere-servicio`)", "",
          "Cada ruta existe con su nombre español y su nombre inglés, con el mismo manejador.", ""]
    o += _tabla(["Método", "Ruta (es)", "Ruta (en)", "Manejador"], http) + ["", "### 4.2 Servidor MCP (`legere-mcp`)", "",
                                                                          "`*` = argumento obligatorio.", ""]
    o += _tabla(["Herramienta", "Nombre en inglés", "Argumentos", "Descripción"], mcp) + ["", "### 4.3 Programas instalados", ""]
    o += _tabla(["Programa", "Punto de entrada"], programas) + ["", "### 4.4 Extras de `pyproject.toml`", ""]
    o += _tabla(["Extra", "Paquetes", "Qué habilita"], extras) + [""]
    return "\n".join(_limpiar_rutas(x) if False else x for x in o).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--comprobar", action="store_true", help="no escribe: sale con 1 si docs/INVENTARIO.md no está al día")
    args = ap.parse_args(argv)
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    nuevo = generar()
    if args.comprobar:
        actual = SALIDA.read_text(encoding="utf-8").replace("\r\n", "\n") if SALIDA.exists() else ""
        if actual == nuevo:
            return 0
        dif = difflib.unified_diff(actual.splitlines(), nuevo.splitlines(), "docs/INVENTARIO.md (actual)",
                                   "generado del código", lineterm="", n=1)
        for i, linea in enumerate(dif):
            if i > 60:
                print("…")
                break
            print(linea)
        print("docs/INVENTARIO.md no está al día: ejecute `python scripts/inventario.py`.", file=sys.stderr)
        return 1
    SALIDA.write_text(nuevo, encoding="utf-8", newline="\n")
    print(f"ok: {SALIDA.relative_to(RAIZ).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(RAIZ))
    raise SystemExit(main())
