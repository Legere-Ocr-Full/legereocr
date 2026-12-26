"""CLI ``legere``: subcomandos info|texto|ocr|pdf|layout|hocr|alto sobre la fachada ``Legere``.

argparse puro (sin dependencias nuevas). Convenciones:

- stdout lleva SOLO los datos pedidos (texto, JSON, layout, ruta del PDF
  generado); los avisos y errores van a stderr.
- ``--paginas`` se expresa 1-based ("3", "1-5", "1-5,8", "4-"); el motor solo
  acepta slices 0-based, así que las selecciones no contiguas se procesan como
  varios tramos consecutivos (nunca se renderizan páginas fuera de la selección).
- Códigos de salida: 0 éxito, 1 error de procesamiento, 2 error de uso.
- Windows no usa UTF-8 al redirigir stdout: ``main`` reconfigura stdout/stderr
  a UTF-8 (``errors="replace"``) antes de imprimir nada.
- Las funciones del módulo de salidas (``pdf_buscable``, ``layout_texto``) se
  importan de forma perezosa dentro de su subcomando: el resto del CLI funciona
  aunque ese módulo aún no esté cableado.
"""

from __future__ import annotations
from . import _entorno

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import legereocr
from legereocr import cli_anonimizar
from legereocr import cli_integridad as integridad
from legereocr import foliacion
from legereocr import comparar, segmentacion
from legereocr import relaciones as capa_relacional
from legereocr._ingles import nombre_perfil_es, opcion_cli, opcion_claves_json, subcomando_cli, traducir_claves
from legereocr.api import Legere
from legereocr.hardware import detectar_hardware
from legereocr.ingesta import IngestaError
from legereocr.motores.dispositivo import describir as describir_dispositivo
from legereocr.perfiles import explicar_auto, resolver_dir_modelos, resolver_perfil
from legereocr.post import union_paginas
from legereocr.tipos import Documento, Pagina

_log = logging.getLogger("legereocr.cli")

CODIGO_OK = 0
CODIGO_PROCESO = 1
CODIGO_USO = 2

_PERFILES = ("auto", "minimo", "equilibrado", "maximo")
# Tope al expandir listas no contiguas: una errata tipo "1-99999999,5" no debe
# materializar millones de índices (los tramos contiguos no expanden nada).
_MAX_PAGINAS_LISTA = 100_000


class ErrorUso(Exception):
    """Error de uso detectado tras el parseo (entrada inválida, rutas en conflicto)."""


# ------------------------------ --paginas ------------------------------

def parsear_paginas(especificacion: str) -> slice | list[int]:
    """Traduce una selección 1-based de páginas a ``slice`` o lista 0-based.

    Formas admitidas, separadas por comas: ``"3"`` (una página), ``"1-5"``
    (rango inclusivo), ``"4-"`` (hasta el final) y ``"-3"`` (desde la primera).
    Una selección contigua se devuelve como ``slice`` (incluida la fusión de
    tramos adyacentes o duplicados: ``"1-3,4-6"`` → ``slice(0, 6)``); el resto,
    como lista ordenada sin duplicados. Los tramos abiertos solo se admiten
    como selección única: una lista finita no puede representar "hasta el final".
    """
    partes = [parte.strip() for parte in especificacion.split(",")]
    if any(not parte for parte in partes):
        raise argparse.ArgumentTypeError(
            f"selección de páginas vacía o con comas de más: {especificacion!r}")
    tramos = [_parsear_tramo(parte) for parte in partes]
    if len(tramos) == 1:
        inicio, fin = tramos[0]
        return slice(inicio, fin)
    abiertos = [parte for (_, fin), parte in zip(tramos, partes) if fin is None]
    if abiertos:
        raise argparse.ArgumentTypeError(
            f"el tramo abierto {abiertos[0]!r} solo se admite como selección única, "
            "no combinado con comas")
    if sum(fin - inicio for inicio, fin in tramos) > _MAX_PAGINAS_LISTA:
        raise argparse.ArgumentTypeError(
            f"selección de páginas desmesurada (más de {_MAX_PAGINAS_LISTA} índices); "
            "usa un rango contiguo tipo \"1-5000\"")
    indices = sorted({i for inicio, fin in tramos for i in range(inicio, fin)})
    if indices[-1] - indices[0] + 1 == len(indices):
        return slice(indices[0], indices[-1] + 1)
    return indices


def _parsear_tramo(parte: str) -> tuple[int, int | None]:
    """``"3"``/``"1-5"``/``"4-"``/``"-3"`` → ``(inicio_0based, fin_0based_excl | None)``."""
    if "-" not in parte:
        numero = _numero_de_pagina(parte)
        return numero - 1, numero
    izquierda, _, derecha = parte.partition("-")
    inicio = _numero_de_pagina(izquierda) if izquierda else 1
    fin = _numero_de_pagina(derecha) if derecha else None
    if fin is not None and fin < inicio:
        raise argparse.ArgumentTypeError(
            f"rango invertido: {parte!r} (el inicio supera al fin)")
    return inicio - 1, fin


def _numero_de_pagina(texto: str) -> int:
    try:
        numero = int(texto)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"página inválida: {texto!r} (se esperan números 1-based: "
            '"3", "1-5", "1-5,8", "4-")') from None
    if numero < 1:
        raise argparse.ArgumentTypeError(
            f"página inválida: {numero} (la numeración empieza en 1)")
    return numero


def _idioma_iso(valor: str) -> str:
    """Tipo argparse de ``--idioma``: un código no soportado es error de uso (2), no de proceso (1)."""
    from legereocr.perfiles import rec_para_idioma
    try:
        rec_para_idioma(valor)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return valor


def _tramos(seleccion: slice | list[int] | None) -> list[slice | None]:
    """Selección del CLI → slices consecutivos para el motor (que solo acepta slice)."""
    if seleccion is None or isinstance(seleccion, slice):
        return [seleccion]
    tramos: list[slice | None] = []
    inicio = previo = seleccion[0]
    for indice in seleccion[1:]:
        if indice != previo + 1:
            tramos.append(slice(inicio, previo + 1))
            inicio = indice
        previo = indice
    tramos.append(slice(inicio, previo + 1))
    return tramos


# ------------------------------ infraestructura ------------------------------

def _configurar_salida_utf8() -> None:
    """stdout/stderr a UTF-8: Windows redirige en cp1252 y el texto OCR es Unicode."""
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass  # flujo sustituido (tests, pipes exóticos): seguir es mejor que romper


def _modelos_defecto() -> str:
    """Carpeta de modelos por defecto (misma resolución que ``Legere()``)."""
    return str(resolver_dir_modelos())


def _crear_legere(args: argparse.Namespace) -> Legere:
    return Legere(perfil=args.perfil, modelos_dir=args.modelos, vlm=getattr(args, "vlm", None),
                  idioma=getattr(args, "idioma", None), codigos=getattr(args, "codigos", False),
                  casillas=getattr(args, "casillas", False),
                  sellos=getattr(args, "sellos", False),
                  firmas_visuales=getattr(args, "firmas_visuales", False))


def _iterar_paginas(args: argparse.Namespace):
    """Itera las páginas seleccionadas en orden, tramo a tramo (RAM plana)."""
    ocr = _crear_legere(args)
    for tramo in _tramos(getattr(args, "paginas", None)):
        yield from ocr.iterar(args.ruta, paginas=tramo,
                              password=getattr(args, "password", None))


def _analizar(args: argparse.Namespace, relaciones: bool = False, regiones: bool = False) -> Documento:
    """``Documento`` completo de la selección (une los tramos no contiguos).

    ``relaciones=True`` aplica la capa relacional (bloques + campos) como
    ``Legere.analizar()``; ``iterar`` es streaming crudo y no la trae.

    Con ``--tablas`` o ``--formulas`` (ocr/markdown/estructura) cada tramo pasa por
    ``Legere.analizar(tablas=True)``: el motor conserva la imagen corregida
    por página y adjunta ``pagina.tablas`` (nivel 3) — la vía streaming de
    ``iterar`` no puede, porque las tablas necesitan los píxeles.
    """
    regiones = regiones and _perfil_con_regiones(args)
    completo = getattr(args, "tablas", False) or getattr(args, "formulas", False) or regiones
    if completo:
        ocr = _crear_legere(args)
        paginas: list[Pagina] = []
        for tramo in _tramos(getattr(args, "paginas", None)):
            paginas.extend(ocr.analizar(
                args.ruta, paginas=tramo, password=getattr(args, "password", None),
                tablas=getattr(args, "tablas", False),
                formulas=getattr(args, "formulas", False), regiones=regiones).paginas)
    else:
        paginas = list(_iterar_paginas(args))
    documento = Documento(paginas=paginas, ruta=str(args.ruta),
                          version_pipeline=legereocr.__version__)
    if relaciones and not completo:
        # la rama --tablas/--formulas ya la aplicó dentro de analizar() (tramo a tramo)
        from legereocr.api import _relaciones_activas
        if _relaciones_activas(True):
            capa_relacional.extraer(documento)
    foliacion.anotar_documento(documento)        # idempotente: vale también para la vía iterar y los tramos
    union_paginas.anotar_documento(documento)    # tablas y párrafos que cruzan de página (con las tablas ya adjuntas)
    _avisar_seleccion_vacia(args, documento.paginas)
    return documento


def _perfil_con_regiones(args: argparse.Namespace) -> bool:
    """¿Markdown/estructura piden las regiones de V3? Sí en ``equilibrado``/``maximo`` (y ``auto``, que resuelve a
    uno de ellos); no en ``minimo`` ni con ``LEGERE_MD_REGIONES=0``. Sin el modelo se omiten en silencio."""
    if (not _entorno.booleano("LEGERE_MD_REGIONES", True)):
        return False
    perfil = str(getattr(args, "perfil", None) or "auto").split("->")[-1].lower()
    if perfil == "auto":    # auto resuelve a minimo en equipos modestos: allí tampoco se pagan las regiones
        from legereocr.hardware import detectar_hardware
        from legereocr.perfiles import _elegir_base
        perfil = _elegir_base(detectar_hardware())
    return perfil != "minimo"


def _avisar_seleccion_vacia(args: argparse.Namespace, paginas: list) -> None:
    """Una ``--paginas`` fuera de rango produce 0 páginas: avisar antes que callar."""
    if not paginas and getattr(args, "paginas", None) is not None:
        print("legere: aviso: la selección de --paginas no coincide con ninguna "
              "página del documento", file=sys.stderr)


def _carpeta_de_salida_valida(destino: Path, opcion: str) -> None:
    """Falla ANTES de procesar (fail fast): destino-directorio o carpeta inexistente.

    Sin esta guarda, un destino que es un directorio pasaría la validación,
    pagaría el OCR completo y moriría al escribir con un PermissionError en
    inglés y exit 1 (cuando es un error de uso, exit 2).
    """
    if destino.is_dir():
        raise ErrorUso(f"la salida '{destino}' para {opcion} es una carpeta, "
                       "no un archivo")
    if not destino.parent.is_dir():
        raise ErrorUso(f"no existe la carpeta '{destino.parent}' para {opcion}")
    if destino.exists() and not os.access(destino, os.W_OK):
        raise ErrorUso(f"la salida '{destino}' para {opcion} existe y es de solo lectura")


def _comprobar_entrada(args: argparse.Namespace) -> None:
    """Falla ANTES de derivar salidas o cargar modelos si la entrada ``ruta`` no es un archivo.

    Sin esta guarda, ``legere word NOEXISTE.pdf`` se quejaba de la carpeta del ``-o`` por defecto.
    """
    ruta = getattr(args, "ruta", None)
    if not isinstance(ruta, str):
        return
    origen = Path(ruta)
    if origen.is_dir():
        raise IngestaError(f"'{origen}' es una carpeta, no un archivo (pase un PDF o una imagen)")
    if not origen.is_file():
        raise IngestaError(f"no existe el archivo '{origen}'")


def _exigir_extension(salida: Path, extension: str, comando: str) -> None:
    if salida.suffix.lower() != extension:
        raise ErrorUso(f"la salida de '{comando}' debe terminar en {extension} (recibí '{salida.name}')")


def _avisar_si_ilegible(pagina: Pagina) -> None:
    if "error" in pagina.diagnostico:
        print(f"legere: aviso: página {pagina.indice + 1} ilegible: "
              f"{pagina.diagnostico['error']}", file=sys.stderr)


def _si(valor: bool) -> str:
    return "sí" if valor else "no"


# ------------------------------ subcomandos ------------------------------

def _motor_efectivo(perfil) -> str:
    """Motor que usarán los modelos pequeños: pedido (``perfil.motor``) y lo que realmente carga."""
    from legereocr.motores import openvino_motor

    pedido = str(getattr(perfil, "motor", "auto") or "auto").lower()
    ov = openvino_motor.disponible()
    if pedido == "ort":
        return "onnxruntime (LEGERE_MOTOR=ort)"
    if pedido == "pagina":
        return ("motor nativo en la página de texto (extensión tesela); tablas, layout y fórmulas como en 'auto': "
                + ("OpenVINO" if ov else "onnxruntime"))
    if pedido == "propio":
        return ("motor Tesela en el reconocedor (extensión tesela); los demás modelos como en 'auto': "
                + ("OpenVINO" if ov else "onnxruntime"))
    if ov:
        return (f"openvino instalado -> {'OpenVINO' if pedido == 'openvino' else 'OpenVINO (auto)'} "
                "en los modelos pequeños; los detectores grandes e INT8 siguen en onnxruntime")
    return (f"onnxruntime (pedido: {pedido}; 'openvino' no instalado: "
            "pip install openvino, extra rapido)")


def _texto_limite_contenedor(limite) -> str:
    """Una línea sobre el límite de CPU/RAM del contenedor detectado (o ``sin límite``)."""
    if not limite:
        return "sin límite detectado"
    motivos = ", ".join(m for m in ("afinidad", "cpus_cgroup", "memoria_mb") if limite.get(m))
    return (f"{limite.get('hilos')} hilos, {float(limite.get('ram_total_mb', 0)) / 1024:.1f} GB"
            + (f" ({motivos})" if motivos else ""))


def _cmd_info(args: argparse.Namespace) -> int:
    """Hardware detectado, perfil ``auto`` resuelto y capacidades opcionales."""
    hw = detectar_hardware()
    perfil = resolver_perfil("auto", hw)
    lineas = [
        f"LegereOCR {legereocr.__version__}",
        "",
        "Hardware detectado:",
        f"  CPU:              {hw['nombre_cpu']}",
        f"  Núcleos:          {hw['nucleos_fisicos']} físicos (vía {hw['metodo_nucleos']}), "
        f"{hw['hilos_logicos']} hilos lógicos",
        f"  RAM:              {hw['ram_total_mb'] / 1024:.1f} GB totales, "
        f"{hw['ram_disponible_mb'] / 1024:.1f} GB disponibles",
        f"  AVX2: {_si(hw['avx2'])} | AVX-512: {_si(hw['avx512'])} | VNNI: {_si(hw['vnni'])}",
        "",
        f"Perfil auto resuelto: {perfil.nombre}",
        f"  Por qué:          {explicar_auto(hw, perfil.nombre)}",
        f"  Modelos:          {perfil.det_modelo} + {perfil.rec_modelo}"
        f"{' (INT8)' if perfil.int8 else ''}",
        f"  Paralelismo:      {perfil.workers} página(s) × {perfil.intra_op} hilos ORT, "
        f"OpenCV con {perfil.cv2_hilos}",
        f"  Reconocedor:      lotes de {perfil.rec_batch}",
        f"  Detector:         lado piso {perfil.det_limite_lado} px "
        f"(detección a >= {perfil.det_dpi_min} dpi), tiling: {_si(perfil.tiling)}",
        f"  ORT:              arena {_si(perfil.arena)}, spinning {_si(perfil.spinning)}",
        f"  Umbral confianza: {perfil.umbral_confianza}",
        f"  Motor ONNX:       {_motor_efectivo(perfil)}",
        f"  Dispositivo:      {describir_dispositivo(perfil.dispositivo)}",
        f"  Contenedor:       {_texto_limite_contenedor(hw.get('limite_contenedor'))}",
        # El default puro es beam "off" sin LM: un LM solo entra opt-in
        # (Legere(dominio=/lm_ruta=) o LEGERE_LM) y entonces el default sube
        # a "dudosas" con pyctcdecode (medido en validación).
        f"  Beam + LM:        {perfil.beam}"
        + (f" (LM {Path(perfil.lm_ruta).name})" if perfil.lm_ruta
           else " (sin LM: opt-in vía dominio=/lm_ruta=/LEGERE_LM)"),
        f"  Idiomas:          {_resumen_idiomas()} (idioma=ISO; medidos: benchmark/idiomas)",
        "",
    ] + _lineas_capacidades(_modelos_defecto())
    print("\n".join(lineas))
    return CODIGO_OK


def _resumen_idiomas() -> str:
    """Códigos aceptados por ``idioma=`` y reconocedores distintos que los cubren."""
    from legereocr.perfiles import IDIOMAS
    return f"{len(IDIOMAS)} códigos, {len(set(IDIOMAS.values()))} reconocedores"


def _lineas_capacidades(modelos_dir: str) -> list[str]:
    """Capacidades opcionales y si su entorno está listo en ESTA instalación.

    - Relaciones (bloques/campos): puro Python, siempre
      disponible — se lista para que el usuario sepa que existe y cómo apagarla.
    - Tablas como registros (nivel 3): exige los modelos opcionales
      ``layout_s`` + ``tabla_slanet`` en la carpeta de modelos.
    - Beam + hotwords: exige ``pyctcdecode`` (extra ``beam``); el
      LM además es opt-in (línea "Beam + LM" del perfil).
    """
    from importlib.util import find_spec

    from legereocr.motores.descarga import ruta_modelo

    faltan = [clave for clave in ("layout_s", "tabla_slanet")
              if not ruta_modelo(clave, modelos_dir).is_file()]
    tablas = ("sí" if not faltan else
              f"no (faltan {'+'.join(faltan)}: python -m "
              "legereocr.motores.descarga layout_s tabla_slanet)")
    beam_listo = find_spec("pyctcdecode") is not None
    return [
        "Capacidades opcionales:",
        "  Relaciones (bloques/campos): sí — analizar() la aplica por defecto "
        "(LEGERE_RELACIONES=0 apaga)",
        f"  Tablas como registros:       {tablas}",
        f"  Beam + hotwords:             {'sí (pyctcdecode instalado)' if beam_listo else 'no (pip install pyctcdecode, extra beam)'}",
    ]


def _cmd_texto(args: argparse.Namespace) -> int:
    """Texto plano por stdout: páginas en orden separadas por línea en blanco.

    Excluye las líneas dudosas (misma política que ``Legere.texto`` y
    ``legere layout``): el ruido bajo el umbral no contamina el texto plano.
    """
    from legereocr.post import lineas_confiables

    contador = 0
    for pagina in _iterar_paginas(args):
        if contador:
            print()
        contador += 1
        _avisar_si_ilegible(pagina)
        print("\n".join(linea.texto
                        for linea in lineas_confiables(pagina) if linea.texto))
    if not contador:
        _avisar_seleccion_vacia(args, [])
    return CODIGO_OK


def _claves_json(datos, args: argparse.Namespace):
    """Claves del JSON que emite el comando: español por defecto, inglés con ``--json-keys en``."""
    return traducir_claves(datos, getattr(args, "json_keys", "es") or "es")


def _documento_json(documento: Documento) -> dict:
    """``asdict(documento)`` + ``tablas`` y ``graficos`` por página cuando el nivel 3 / el lector de gráficos
    los aportó.

    ``Pagina.tablas`` y ``Pagina.graficos`` son atributos dinámicos (``asdict`` no los ve): la clave
    solo aparece en las páginas que la tienen, igual que en ``estructura``.
    """
    from legereocr.salidas.estructura import extras_campo  # perezoso
    if "union_paginas" not in documento.diagnostico and any(getattr(p, "tablas", None) for p in documento.paginas):
        union_paginas.anotar_documento(documento)      # la vía de lote no pasa por ``_analizar``
    datos = asdict(documento)
    for pagina, pagina_json in zip(documento.paginas, datos["paginas"]):
        # atributos de dominio del Campo: solo cuando tienen valor (sin dominio= la salida no cambia)
        for campo, campo_json in zip(pagina.campos, pagina_json.get("campos", [])):
            for clave in ("tipo", "valido", "corregido", "valor_original"):
                campo_json.pop(clave, None)
            campo_json.update(extras_campo(campo))
        tablas = getattr(pagina, "tablas", None) or []
        if tablas:
            pagina_json["tablas"] = [asdict(t) if is_dataclass(t) else t for t in tablas]
            # enlace de continuación: la tabla partida entre páginas dice de cuál viene y en cuál sigue
            for i, tabla_json in enumerate(pagina_json["tablas"]):
                enlace = union_paginas.enlaces_tabla(documento, pagina.indice, i)
                if enlace:
                    tabla_json["continuacion"] = enlace
        graficos = getattr(pagina, "graficos", None) or []
        if graficos:   # ``Pagina.graficos`` (LEGERE_GRAFICOS / graficos=): campo opcional, solo donde hay
            pagina_json["graficos"] = [g.a_dict() for g in graficos]
    return datos


def _cmd_ocr(args: argparse.Namespace) -> int:
    """JSON canónico del documento a archivo o stdout; ``--resumen`` tabula por página."""
    destino = Path(args.json) if args.json and args.json != "-" else None
    integridad.exigir_manifiesto_viable(args, destino is not None)
    if destino is not None:                            # antes de pagar el OCR
        if _es_mismo_archivo(Path(args.ruta), destino):
            raise ErrorUso(
                f"la salida de --json '{destino}' es el documento de entrada "
                "y jamás se sobrescribe; elige otra ruta")
        _carpeta_de_salida_valida(destino, "--json")
    documento = _analizar(args, relaciones=True)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    contenido = json.dumps(_claves_json(_documento_json(documento), args), ensure_ascii=False, indent=1)
    if destino is not None:
        destino.write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: JSON escrito en {destino}", file=sys.stderr)
        integridad.manifiesto_si_pedido(args, args.ruta, [destino], {"comando": "ocr"})
    elif args.json == "-" or not args.resumen:
        # Sin --json, el JSON va a stdout salvo que --resumen lo sustituya por
        # la tabla (mezclar ambos en stdout rompería a quien parsee el JSON).
        print(contenido)
    if args.resumen:
        _imprimir_resumen(documento.paginas, documento)
    return CODIGO_OK


def _cmd_lote(args: argparse.Namespace) -> int:
    """Varios archivos en un solo pase: las páginas comparten el pool y cada uno escribe su JSON.

    Un archivo malo no tumba a los demás: se avisa, se sigue y el código de salida es 1.
    """
    salida = Path(args.salida)
    if salida.exists() and not salida.is_dir():
        raise ErrorUso(f"--salida '{salida}' existe y no es una carpeta")
    salida.mkdir(parents=True, exist_ok=True)
    usados: set[str] = set()
    creados: list[Path] = []
    ocr = _crear_legere(args)
    fallos = 0
    try:
        for resultado in ocr.iterar_lote(args.rutas, password=getattr(args, "password", None),
                                         tablas=args.tablas):
            if not resultado.ok:
                fallos += 1
                print(f"legere: error en '{resultado.ruta}': "
                      f"{type(resultado.error).__name__}: {resultado.error}", file=sys.stderr)
                continue
            base = Path(resultado.ruta).stem
            nombre, n = base, 1
            # casefold: en Windows y macOS «Doc.json» y «doc.json» son el mismo archivo.
            while (nombre.casefold() in usados
                   or _ya_creado(salida / f"{nombre}.json", creados)):
                n += 1
                nombre = f"{base}_{n}"
            usados.add(nombre.casefold())
            destino = salida / f"{nombre}.json"
            contenido = json.dumps(_claves_json(_documento_json(resultado.documento), args), ensure_ascii=False, indent=1)
            destino.write_text(contenido + "\n", encoding="utf-8", newline="\n")
            creados.append(destino)
            print(f"legere: {resultado.ruta} -> {destino} "
                  f"({len(resultado.documento.paginas)} página(s))", file=sys.stderr)
    finally:
        ocr.cerrar()
    if fallos:
        print(f"legere: {fallos} archivo(s) con error", file=sys.stderr)
    return CODIGO_PROCESO if fallos else CODIGO_OK


def _ya_creado(destino: Path, creados: list[Path]) -> bool:
    """True si ``destino`` es, para el sistema de archivos, uno que esta corrida ya escribió.

    Cubre los alias que el nombre no delata (normalización Unicode, enlaces).
    """
    return destino.exists() and any(_es_mismo_archivo(destino, previo) for previo in creados)


def _imprimir_resumen(paginas: list[Pagina], documento: Documento | None = None) -> None:
    """Tabla por página: líneas, confianza media (líneas con texto), origen, tiempo y folio leído."""
    hay_folio = any("folio" in p.diagnostico for p in paginas)
    filas = [("página", "líneas", "confianza", "origen", "tiempo_ms") + (("folio",) if hay_folio else ())]
    for pagina in paginas:
        confianzas = [linea.confianza for linea in pagina.lineas if linea.texto.strip()]
        media = f"{sum(confianzas) / len(confianzas):.3f}" if confianzas else "-"
        origen = "error" if "error" in pagina.diagnostico else pagina.origen_texto
        filas.append((str(pagina.indice + 1), str(len(pagina.lineas)), media,
                      origen, f"{pagina.tiempo_ms:.1f}") + _celda_folio(pagina, hay_folio))
    anchos = [max(len(fila[columna]) for fila in filas)
              for columna in range(len(filas[0]))]
    for fila in filas:
        print("  ".join(celda.rjust(ancho) for celda, ancho in zip(fila, anchos)))
    total_s = sum(p.tiempo_ms for p in paginas) / 1000.0
    print(f"total: {len(paginas)} página(s), {sum(len(p.lineas) for p in paginas)} "
          f"línea(s), {total_s:.1f} s (suma por página)")
    for pagina in paginas:        # control de calidad: solo lo que merece atención
        c = pagina.calidad or {}
        if c.get("recomendacion", "ok") != "ok":
            print(f"calidad: página {pagina.indice + 1}: {c.get('mensaje')} (puntaje {c.get('puntaje')})")
        if "duplicada_de" in c:
            print(f"calidad: página {pagina.indice + 1} repite la página {c['duplicada_de'] + 1} "
                  f"({c.get('tipo_duplicado')})")
    _imprimir_foliacion_y_codigos(paginas, documento)


def _celda_folio(pagina: Pagina, hay_folio: bool) -> tuple:
    if not hay_folio:
        return ()
    f = pagina.diagnostico.get("folio")
    return ((str(f["valor"]) if f else "-"),)


def _imprimir_foliacion_y_codigos(paginas: list[Pagina], documento: Documento | None) -> None:
    """Avisos de la secuencia de folios y recuento de códigos (el contenido de un código no se imprime crudo)."""
    f = (documento.diagnostico.get("foliacion") if documento is not None else None) or {}
    for a in f.get("avisos", []):
        if a.get("severidad") == "aviso":
            print(f"foliación: {a['mensaje']}")
    n_cod = sum(len(p.diagnostico.get("codigos", [])) for p in paginas)
    if n_cod:
        tipos = sorted({c["tipo"] for p in paginas for c in p.diagnostico.get("codigos", [])})
        print(f"códigos: {n_cod} en {sum(1 for p in paginas if p.diagnostico.get('codigos'))} página(s) "
              f"({', '.join(tipos)}); el contenido está en el JSON (texto no confiable)")


def _kw_descifrar(args: argparse.Namespace) -> dict:
    """``conservar_cifrado=False`` solo con ``--descifrar``: si no, la fachada usa su defecto (sale cifrado)."""
    return {"conservar_cifrado": False} if getattr(args, "descifrar", False) else {}


def _cmd_pdf(args: argparse.Namespace) -> int:
    """Genera el PDF buscable junto al original (o en ``-o SALIDA``).

    Acepta .pdf (capa invisible sobre el original) y también imágenes (el PDF
    base se construye desde sus frames). ``--presentable`` reconstruye cada
    página OCR desde la imagen corregida del pipeline; ``--mrc`` (exige
    ``--presentable``) la divide en máscara de tinta G4 + fondo JPEG agresivo;
    ``--pdfa`` marca PDF/A-2B. Todo va por ``Legere.pdf_buscable`` (un pase).
    """
    from legereocr.ingesta import EXTENSIONES_IMAGEN

    if args.mrc and not args.presentable:
        raise ErrorUso("--mrc requiere --presentable: la máscara MRC-lite se "
                       "construye sobre la página reconstruida (el modo fiel "
                       "no toca los píxeles)")
    if args.transcrito and (args.presentable or args.mrc or args.pdfa):
        raise ErrorUso("--transcrito es un modo aparte (texto real visible, "
                       "sin imagen) y no se combina con --presentable/--mrc/"
                       "--pdfa: su fuente base-14 no va embebida (sin PDF/A)")
    origen = Path(args.ruta)
    if origen.suffix.lower() not in EXTENSIONES_IMAGEN | {".pdf"}:
        soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
        raise ErrorUso(
            f"'legere pdf' acepta .pdf o una imagen ({soportadas}); "
            f"recibí {origen.name!r}")
    salida = _resolver_salida_pdf(origen, args.salida)
    if (args.presentable or args.transcrito) and _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el original y en modo "
                       "presentable/transcrito jamás se sobrescribe; elige otra ruta")
    if args.transcrito:
        import legereocr.tablas as mod_tablas

        ocr = _crear_legere(args)
        if not mod_tablas.modelos_disponibles(ocr._modelos_dir):
            print("aviso: modelos de tablas/figuras no disponibles; el "
                  "transcrito saldrá sin bordes de tabla ni figuras "
                  "(python -m legereocr.motores.descarga layout_s tabla_slanet)",
                  file=sys.stderr)
        documento = ocr.pdf_transcrito(str(origen), salida,
                                       password=getattr(args, "password", None),
                                       **_kw_descifrar(args))
        for pagina in documento.paginas:
            _avisar_si_ilegible(pagina)
        print(salida)
        integridad.manifiesto_si_pedido(args, origen, [salida], {"comando": "pdf", "modo": "transcrito"})
        return CODIGO_OK
    documento = _crear_legere(args).pdf_buscable(
        str(origen), str(salida),
        modo="presentable" if args.presentable else "fiel",
        mrc_lite=args.mrc, pdfa=args.pdfa,
        password=getattr(args, "password", None),
        **({"indice_layout": True} if getattr(args, "indice_layout", False) else {}),
        **_kw_descifrar(args))
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    print(salida)
    integridad.manifiesto_si_pedido(args, origen, [salida], {
        "comando": "pdf", "modo": "presentable" if args.presentable else "fiel",
        "mrc": bool(args.mrc), "pdfa": bool(args.pdfa)})
    return CODIGO_OK


def _resolver_salida_pdf(origen: Path, salida_pedida: str | None) -> Path:
    """Ruta de salida del PDF buscable. JAMÁS el original; el default no pisa nada.

    Sin ``-o``: junto al original con sufijo ``_buscable.pdf``; si ya existe se
    prueba ``_buscable_2.pdf``, ``_buscable_3.pdf``, ... Con ``-o`` se respeta
    la ruta pedida (sobrescribiéndola si existe), salvo que apunte al original.
    """
    if salida_pedida is not None:
        salida = Path(salida_pedida)
        if _es_mismo_archivo(origen, salida):
            raise ErrorUso(
                f"la salida '{salida}' es el PDF original y jamás se sobrescribe; "
                "elige otra ruta u omite -o para usar el sufijo _buscable")
        _carpeta_de_salida_valida(salida, "-o")        # antes de pagar el OCR
        return salida
    salida = origen.with_name(origen.stem + "_buscable.pdf")
    numero = 2
    while salida.exists():
        salida = origen.with_name(f"{origen.stem}_buscable_{numero}.pdf")
        numero += 1
    return salida


def _es_mismo_archivo(a: Path, b: Path) -> bool:
    """True si ambas rutas apuntan al mismo archivo (case-insensitive en Windows)."""
    try:
        return os.path.samefile(a, b)
    except OSError:  # alguna no existe aún: comparación léxica normalizada
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _cmd_layout(args: argparse.Namespace) -> int:
    """Texto con el layout espacial preservado (proyección a cuadrícula)."""
    from legereocr.salidas.layout_texto import layout_texto  # perezoso (módulo de salidas)

    documento = _analizar(args)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    print(layout_texto(documento))
    return CODIGO_OK


def _cmd_markdown(args: argparse.Namespace) -> int:
    """Markdown semántico (capa relacional): títulos, párrafos, listas y campos."""
    from legereocr.salidas.markdown import markdown  # perezoso (módulo de salidas)

    documento = _analizar(args, regiones=True)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    print(markdown(documento, sin_marginales=getattr(args, "sin_marginales", False),
                   sin_figuras=getattr(args, "sin_figuras", False)))
    return CODIGO_OK


def _cmd_estructura(args: argparse.Namespace) -> int:
    """JSON semántico (bloques + campos + tablas si hay) a stdout o ``--json``."""
    from legereocr.salidas.estructura import estructura  # perezoso

    destino = Path(args.json) if args.json and args.json != "-" else None
    if destino is not None:                            # antes de pagar el OCR
        if _es_mismo_archivo(Path(args.ruta), destino):
            raise ErrorUso(
                f"la salida de --json '{destino}' es el documento de entrada "
                "y jamás se sobrescribe; elige otra ruta")
        _carpeta_de_salida_valida(destino, "--json")
    documento = _analizar(args, regiones=True)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    contenido = json.dumps(_claves_json(estructura(documento), args), ensure_ascii=False, indent=1)
    if destino is not None:
        destino.write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: estructura escrita en {destino}", file=sys.stderr)
    else:
        print(contenido)
    return CODIGO_OK


def _cmd_hocr(args: argparse.Namespace) -> int:
    """hOCR 1.2 (XHTML) a stdout o, con ``-o``, al archivo pedido."""
    from legereocr.salidas.hocr import hocr  # perezoso, antes de pagar el OCR

    return _emitir_vista_xml(args, hocr, "hOCR")


def _cmd_alto(args: argparse.Namespace) -> int:
    """ALTO v4 (XML) a stdout o, con ``-o``, al archivo pedido."""
    from legereocr.salidas.alto import alto  # perezoso, antes de pagar el OCR

    return _emitir_vista_xml(args, alto, "ALTO")


def _cmd_tablas(args: argparse.Namespace) -> int:
    """Tablas como registros (``legereocr.tablas``): Markdown, CSV o JSON.

    Recorre las páginas seleccionadas conservando la imagen corregida
    (``Legere._procesar_pagina(..., devolver_imagen=True)``, el mismo contrato
    interno estable de ``compat.paddle``), extrae las tablas de cada una y las
    emite por stdout en el formato pedido (``--md`` por defecto). Los metadatos
    por tabla (página, región, confianza, dudosa) van a stderr — stdout lleva
    SOLO los datos. Páginas nativas (sin imagen) se saltan con aviso: el
    módulo de tablas necesita píxeles y cajas, no capa de texto.
    """
    from dataclasses import asdict as _asdict

    import legereocr.tablas as mod_tablas
    from legereocr import ingesta

    if args.pagina is not None and args.pagina < 1:
        raise ErrorUso(f"--pagina inválida: {args.pagina} (la numeración "
                       "empieza en 1)")
    ocr = _crear_legere(args)
    seleccion = slice(args.pagina - 1, args.pagina) if args.pagina else None
    modelos_dir = args.modelos or _modelos_defecto()

    encontradas: list[tuple[int, object]] = []     # (índice de página, Tabla)
    paginas_vistas = 0
    for cruda in ingesta.iterar_paginas(args.ruta, paginas=seleccion,
                                        password=args.password):
        pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True,
                                              imagen_nativas=True)
        paginas_vistas += 1
        _avisar_si_ilegible(pagina)
        if imagen is None:
            if "error" not in pagina.diagnostico:
                print(f"legere: aviso: página {pagina.indice + 1} es nativa "
                      "sin geometría (capa de texto sin cajas): se salta — "
                      "sin cajas de palabra no hay tablas que extraer",
                      file=sys.stderr)
            continue
        for tabla in mod_tablas.extraer_tablas(pagina, imagen,
                                               modelos_dir=modelos_dir,
                                               perfil=ocr.perfil):
            encontradas.append((pagina.indice, tabla))
    if not paginas_vistas and args.pagina is not None:
        print("legere: aviso: la página pedida con --pagina no existe en el "
              "documento", file=sys.stderr)

    if args.formato == "json":
        print(json.dumps(_claves_json([{"pagina": indice + 1, **_asdict(tabla)}
                                       for indice, tabla in encontradas], args),
                         ensure_ascii=False, indent=1))
        return CODIGO_OK

    for n, (indice, tabla) in enumerate(encontradas):
        print(f"legere: tabla {n + 1} (página {indice + 1}): "
              f"{tabla.n_filas}x{tabla.n_columnas}, "
              f"región {[round(v) for v in tabla.region]}, "
              f"confianza {tabla.confianza_region}"
              + (f", DUDOSA ({tabla.motivo_dudosa})" if tabla.dudosa else ""),
              file=sys.stderr)
        if n:
            print()
        titulo = str(tabla.verificacion.get("titulo") or "").strip()
        if titulo and args.formato == "md":
            from legereocr.salidas.markdown import _texto_md
            print(_texto_md(" ".join(titulo.split())))      # la fila de título no es encabezado: va encima, una vez
            print()
        print(tabla.markdown() if args.formato == "md" else tabla.csv(), end="")
        print()
    if not encontradas:
        print("legere: aviso: ninguna tabla detectada", file=sys.stderr)
    return CODIGO_OK


def _cmd_excel(args: argparse.Namespace) -> int:
    """Exporta el documento a un libro Excel ``.xlsx`` listo para datos.

    Una hoja por tabla (aplanada, con números, moneda, porcentajes y fechas
    tipados, encabezado inmovilizado y autofiltro) más ``Índice``, ``Texto`` y
    ``Campos``. Necesita ``openpyxl`` (extra opcional ``excel``); las tablas sin
    reglas necesitan además los modelos de tablas.
    """
    if args.pagina is not None and args.pagina < 1:
        raise ErrorUso(f"--pagina inválida: {args.pagina} (la numeración "
                       "empieza en 1)")
    _comprobar_entrada(args)
    origen = Path(args.ruta)
    salida = Path(args.salida) if args.salida else origen.with_suffix(".xlsx")
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; "
                       "elige otra ruta para el .xlsx")
    _exigir_extension(salida, ".xlsx", "excel")
    _carpeta_de_salida_valida(salida, "-o")
    from legereocr.salidas.excel import _openpyxl
    _openpyxl()                                    # sin el extra: la receta de instalación ANTES de pagar el OCR
    ocr = _crear_legere(args)
    documento = ocr.excel(str(origen), str(salida), password=args.password,
                       pagina=args.pagina)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    print(salida)
    integridad.manifiesto_si_pedido(args, origen, [salida], {"comando": "excel", "pagina": args.pagina})
    return CODIGO_OK


def _cmd_mejorar(args: argparse.Namespace) -> int:
    """Mejora de imagen SIN OCR: no crea ``Legere``; solo baja (primera vez) los modelos de sus jueces y UVDoc."""
    from legereocr.mejora import escribir_mejoradas, iterar_mejoradas

    _comprobar_entrada(args)
    origen = Path(args.ruta)
    salida = (Path(args.salida) if args.salida else
              origen.with_name(f"{origen.stem}_mejorada"
                               f"{'.pdf' if origen.suffix.lower() == '.pdf' else origen.suffix}"))
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; "
                       "elige otra ruta")
    _carpeta_de_salida_valida(salida, "-o")
    paginas: list = []
    tramos = _tramos(getattr(args, "paginas", None))

    def flujo():
        for tramo in tramos:
            for pagina in iterar_mejoradas(origen, paginas=tramo,
                                           password=getattr(args, "password", None)):
                paginas.append(pagina)
                yield pagina

    try:
        escritas = escribir_mejoradas(flujo(), salida, origen=origen)
    except ValueError as exc:
        raise ErrorUso(str(exc)) from exc
    for pagina in paginas:
        que = ", ".join(pagina.aplicado) if pagina.aplicado else "intacta"
        print(f"legere: página {pagina.indice + 1}: {que}", file=sys.stderr)
    for ruta in escritas:
        print(ruta)
    return CODIGO_OK


def _cmd_word(args: argparse.Namespace) -> int:
    """Reconstruye el documento como Word (.docx) editable: párrafos + tablas nativas.

    Vuelve el escaneo a algo como su Word original — texto corrido en párrafos y
    los recuadros/tablas como TABLAS DE WORD reales (celdas), con las figuras
    como imagen. Necesita ``python-docx`` (extra ``word``) y, para las tablas/
    figuras, los modelos de layout.
    """
    from legereocr.ingesta import EXTENSIONES_IMAGEN

    _comprobar_entrada(args)
    origen = Path(args.ruta)
    if origen.suffix.lower() not in EXTENSIONES_IMAGEN | {".pdf"}:
        soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
        raise ErrorUso(f"'legere word' acepta .pdf o una imagen ({soportadas}); "
                       f"recibí {origen.name!r}")
    salida = Path(args.salida) if args.salida else origen.with_suffix(".docx")
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; "
                       "elige otra ruta para el .docx")
    _exigir_extension(salida, ".docx", "word")
    _carpeta_de_salida_valida(salida, "-o")
    from legereocr.salidas.word import _docx
    _docx()                                        # sin el extra: la receta de instalación ANTES de pagar el OCR
    ocr = _crear_legere(args)
    documento = ocr.word(str(origen), str(salida),
                         password=getattr(args, "password", None))
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    print(salida)
    integridad.manifiesto_si_pedido(args, origen, [salida], {"comando": "word"})
    return CODIGO_OK


def _reducir_cli(valor):
    """``--reducir``: ``off``, ``auto``, ``autoN`` o un factor 0.1-1."""
    if valor in (None, "off") or str(valor).startswith("auto"):
        return valor
    try:
        return float(valor)
    except ValueError:
        raise ErrorUso(f"--reducir: 'auto', 'autoN' o un factor entre 0.1 y 1; recibí {valor!r}") from None


def _cmd_svg(args: argparse.Namespace) -> int:
    """Salida VECTORIAL: SVG (o PDF vectorial con ``--pdf``) con las letras calcadas, no pegadas como imagen."""
    from legereocr.ingesta import EXTENSIONES_IMAGEN

    _comprobar_entrada(args)
    origen = Path(args.ruta)
    if origen.suffix.lower() not in EXTENSIONES_IMAGEN | {".pdf"}:
        soportadas = ", ".join(sorted(EXTENSIONES_IMAGEN))
        raise ErrorUso(f"'legere svg' acepta .pdf o una imagen ({soportadas}); recibí {origen.name!r}")
    if not 0 < args.tol <= 2:                  # NaN también falla (con <=/> pasaba y cambiaba el trazo sin avisar)
        raise ErrorUso("--tol debe estar en (0, 2] px (0.1 o menos para no deformar letras chicas)")
    ext = ".pdf" if args.pdf else ".svg"
    salida = Path(args.salida) if args.salida else (
        origen.with_name(origen.stem + "_vectorial.pdf") if args.pdf else origen.with_suffix(".svg"))
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; elige otra ruta")
    if salida.suffix.lower() != ext:
        raise ErrorUso(f"la salida debe terminar en {ext} (con --pdf: .pdf; sin él: .svg)")
    _carpeta_de_salida_valida(salida, "-o")
    pre = args.pre if args.pre not in (None, "ninguna", "legere") else None
    documento = _crear_legere(args).svg(
        str(origen), str(salida), modo=args.modo, pdf=args.pdf, password=getattr(args, "password", None),
        tol=args.tol, niveles=args.niveles, relleno=args.relleno, pre=pre, calibrar_nivel=args.calibrar_nivel,
        ruido=args.ruido, reducir=_reducir_cli(args.reducir), precision=args.precision)
    archivos = documento.diagnostico.get("vectorial_archivos") or [str(salida)]
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
        for aviso in (pagina.diagnostico.get("vectorial") or {}).get("avisos", []):
            print(f"aviso: página {pagina.indice + 1}: {aviso}", file=sys.stderr)
    for a in archivos:
        print(a)
    integridad.manifiesto_si_pedido(args, origen, [Path(a) for a in archivos],
                                    {"comando": "svg", "modo": args.modo, "pdf": bool(args.pdf)})
    return CODIGO_OK


def _cmd_segmentos(args: argparse.Namespace) -> int:
    """Segmentos traducibles (JSON) a stdout o ``--json``: id, tipo, texto, caja y tramos «no traducir»."""
    destino = Path(args.json) if args.json and args.json != "-" else None
    if destino is not None:                            # antes de pagar el OCR
        if _es_mismo_archivo(Path(args.ruta), destino):
            raise ErrorUso(
                f"la salida de --json '{destino}' es el documento de entrada "
                "y jamás se sobrescribe; elige otra ruta")
        _carpeta_de_salida_valida(destino, "--json")
    segmentos = _crear_legere(args).segmentos(args.ruta, password=getattr(args, "password", None))
    contenido = json.dumps(_claves_json([s.a_dict() for s in segmentos], args), ensure_ascii=False, indent=1)
    if destino is not None:
        destino.write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: {len(segmentos)} segmentos escritos en {destino}", file=sys.stderr)
    else:
        print(contenido)
    return CODIGO_OK


def _sin_claves_repetidas(pares: list) -> dict:
    """``object_pairs_hook`` que rechaza un id repetido: con dos traducciones del mismo segmento, callarse la primera es mentir."""
    resultado: dict = {}
    for clave, valor in pares:
        if clave in resultado:
            raise ValueError(f"id repetido en el JSON: {clave[:60]!r}")
        resultado[clave] = valor
    return resultado


def _texto_de_segmento(s):
    """Un segmento con ``text`` (salida de ``--json-keys en``) vale como uno con ``texto``; con los dos, error."""
    if isinstance(s, dict) and "text" in s:
        if "texto" in s:
            raise ErrorUso("un segmento trae 'texto' y 'text' a la vez: use solo uno de los dos nombres")
        s = {("texto" if k == "text" else k): v for k, v in s.items()}
    return s


def _cmd_reinsertar(args: argparse.Namespace) -> int:
    """Pone las traducciones ``{id: texto}`` y escribe md / json / docx / pdf transcrito con el layout."""
    origen = Path(args.ruta)
    salida = Path(args.salida)
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; elige otra ruta")
    if salida.suffix.lower() not in (".md", ".json", ".docx", ".pdf"):
        raise ErrorUso("la salida de 'reinsertar' debe terminar en .md, .json, .docx o .pdf")
    _carpeta_de_salida_valida(salida, "-o")
    try:
        crudo = json.loads(Path(args.traducciones).read_text(encoding="utf-8"), object_pairs_hook=_sin_claves_repetidas)
    except (OSError, ValueError) as error:
        raise ErrorUso(f"no pude leer las traducciones '{args.traducciones}': {error}") from error
    if isinstance(crudo, list):                        # también acepta la lista de segmentos con "texto" traducido
        crudo = [_texto_de_segmento(s) for s in crudo]
        pares = [(s["id"], s["texto"]) for s in crudo if isinstance(s, dict) and "id" in s and "texto" in s]
        if any(not isinstance(i, str) for i, _ in pares):
            raise ErrorUso("cada segmento de la lista debe traer un 'id' de texto")
        if len({i for i, _ in pares}) != len(pares):
            raise ErrorUso("hay ids repetidos en la lista de traducciones; cada segmento va una sola vez")
        crudo = dict(pares)
    if not isinstance(crudo, dict):
        raise ErrorUso("las traducciones deben ser un objeto JSON {id: texto}")
    try:
        documento = _crear_legere(args).reinsertar(
            str(origen), crudo, salida, password=getattr(args, "password", None))
    except (TypeError, ValueError) as error:
        raise ErrorUso(str(error)) from error
    informe = documento.diagnostico.get("traduccion", {})
    for aviso in informe.get("avisos", []):
        print(f"aviso: {aviso['id']}: {aviso['tipo']}: {aviso['detalle']}", file=sys.stderr)
    print(f"legere: {informe.get('reinsertados', 0)} de {informe.get('segmentos', 0)} segmentos reinsertados",
          file=sys.stderr)
    print(salida)
    return CODIGO_OK


def _cmd_traducir(args: argparse.Namespace) -> int:
    """OCR + traducción local (es<->en, extra ``traducir``) + salida con el layout: md / json / docx / pdf transcrito."""
    origen = Path(args.ruta)
    salida = Path(args.salida)
    if _es_mismo_archivo(origen, salida):
        raise ErrorUso(f"la salida '{salida}' es el documento de entrada; elige otra ruta")
    if salida.suffix.lower() not in (".md", ".json", ".docx", ".pdf"):
        raise ErrorUso("la salida de 'traducir' debe terminar en .md, .json, .docx o .pdf")
    _carpeta_de_salida_valida(salida, "-o")
    destino = args.a.lower()
    de = (args.de or ("es" if destino == "en" else "en")).lower()
    if destino not in ("es", "en") or de not in ("es", "en") or destino == de:
        raise ErrorUso("'traducir' admite solo es->en y en->es: --a es|en (y --de el contrario)")
    glosario: dict = {}
    if args.glosario_legal:
        from legereocr.dominios import es_legal
        glosario.update(es_legal.glosario_traduccion(de, destino))
    if args.glosario:
        try:
            propio = json.loads(Path(args.glosario).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ErrorUso(f"no pude leer el glosario '{args.glosario}': {error}") from error
        if not isinstance(propio, dict) or not all(isinstance(k, str) for k in propio):
            raise ErrorUso("el glosario debe ser un objeto JSON {origen: destino}")
        glosario.update(propio)
    try:
        documento = _crear_legere(args).traducir(
            str(origen), a=destino, de=de, salida=salida, glosario=glosario or None, precision=args.precision,
            beam=args.beam, password=getattr(args, "password", None), modelos_traduccion=args.modelos_traduccion)
    except (TypeError, ValueError) as error:
        raise ErrorUso(str(error)) from error
    informe = documento.diagnostico.get("traduccion", {})
    motor = informe.get("motor", {})
    for aviso in informe.get("avisos", []):
        print(f"aviso: {aviso['id']}: {aviso['tipo']}: {aviso['detalle']}", file=sys.stderr)
    for motivo, ids in motor.get("sin_traducir", {}).items():
        print(f"aviso: {len(ids)} segmentos sin traducir ({motivo}): se dejan con su texto original", file=sys.stderr)
    print(f"legere: {motor.get('traducidos', 0)} de {motor.get('segmentos', 0)} segmentos traducidos "
          f"({de}->{destino}, {motor.get('precision', '')}, {motor.get('segundos', 0)} s)", file=sys.stderr)
    print(salida)
    return CODIGO_OK


def _emitir_vista_xml(args: argparse.Namespace, exportar, nombre: str) -> int:
    """Tronco común de ``hocr`` y ``alto``: validar ``-o``, analizar, emitir.

    Con ``-o`` el XML va al archivo (jamás la entrada, fail fast como
    ``--json``) y stderr lleva el aviso; sin ``-o`` el XML es el único stdout.
    """
    destino = Path(args.salida) if args.salida else None
    if destino is not None:                            # antes de pagar el OCR
        if _es_mismo_archivo(Path(args.ruta), destino):
            raise ErrorUso(f"la salida '{destino}' es el documento de entrada "
                           "y jamás se sobrescribe; elige otra ruta")
        _carpeta_de_salida_valida(destino, "-o")
    documento = _analizar(args)
    for pagina in documento.paginas:
        _avisar_si_ilegible(pagina)
    contenido = exportar(documento)
    if destino is None:
        sys.stdout.write(contenido)
        if not contenido.endswith("\n"):
            sys.stdout.write("\n")
    else:
        destino.write_text(contenido, encoding="utf-8", newline="\n")
        print(f"legere: {nombre} escrito en {destino}", file=sys.stderr)
    return CODIGO_OK


# ------------------------------ parser y main ------------------------------

def construir_parser() -> argparse.ArgumentParser:
    """Parser de ``legere``: subcomandos y opciones en inglés (nombre principal) y en español (alias).

    Cada opción larga lleva sus dos nombres en el MISMO argumento y conserva el ``dest`` de siempre; cada
    subcomando se registra con el nombre inglés y el español como alias de argparse. La tabla única está en
    ``legereocr/_ingles.py`` (``CLI_SUBCOMANDOS``, ``CLI_OPCIONES``); ``docs/API-EN.md`` la documenta.
    """
    parser = argparse.ArgumentParser(
        prog="legere",
        description="LegereOCR: general-purpose multilingual OCR for documents - plain text, canonical JSON, layout and "
                    "searchable PDF. Subcommands and long options also accept their Spanish names "
                    "(e.g. 'structure' = 'estructura', '--output' = '--salida').",
        epilog="Exit codes: 0 success, 1 processing error, 2 usage error.")
    parser.add_argument("--version", action="version",
                        version=f"legere {legereocr.__version__}")
    subcomandos = parser.add_subparsers(dest="comando", metavar="SUBCOMMAND",
                                        title="subcommands")

    comunes = argparse.ArgumentParser(add_help=False)
    comunes.add_argument("--verbose", action="store_true",
                         help="enable INFO logging (to stderr)")

    motor = argparse.ArgumentParser(add_help=False)
    opcion_cli(motor, "--perfil", type=nombre_perfil_es, choices=_PERFILES, default="auto",
               metavar="{auto,light,balanced,accurate}",
               help="execution profile (default: auto, by hardware); the Spanish names "
                    "minimo/equilibrado/maximo are also accepted")
    opcion_cli(motor, "--modelos", metavar="DIR", default=None,
               help="folder with the ONNX models (default: $LEGERE_MODELOS, ./modelos or modelos/ "
                    "next to the package)")
    motor.add_argument("--vlm", metavar="URL", default=None,
                       help="consensus with a local VLM (servicios/vlm) over the lines with dates/amounts/"
                            "codes; also LEGERE_VLM. Opt-in: without a URL there is no network. "
                            "Per-page budget: LEGERE_VLM_MAX (8)")
    opcion_cli(motor, "--idioma", type=_idioma_iso, metavar="ISO", default=None,
               help="document language (ISO 639-1: ko, ru, ar, hi, th, el, zh, ja...). Without it: "
                    "Latin script (the default recognizer). Other languages: the recognizer is downloaded on demand")
    motor.add_argument("--password", metavar="PASSWORD", default=None,
                       help="password of an encrypted PDF (without it an encrypted PDF fails with "
                            "PdfCifradoError)")

    seleccion = argparse.ArgumentParser(add_help=False)
    opcion_cli(seleccion, "--paginas", type=parsear_paginas, default=None, metavar="SELECTION",
               help='1-based pages: "3", "1-5", "1-5,8" or "4-" (to the end)')

    p_info = subcomando_cli(
        subcomandos, "info", parents=[comunes],
        help="detected hardware and the resolved auto profile",
        description="Shows the detected hardware (CPU, RAM, instructions) and the 'auto' profile that "
                    "would be resolved on this machine.")
    p_info.set_defaults(funcion=_cmd_info)

    p_texto = subcomando_cli(
        subcomandos, "texto", parents=[comunes, motor, seleccion],
        help="print the plain text of the document",
        description="Extracts the document text (OCR or the PDF's native layer) and prints it to stdout "
                    "in UTF-8, one blank line between pages.")
    p_texto.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    p_texto.set_defaults(funcion=_cmd_texto)

    segmentacion.registrar_cli(subcomandos, [comunes, motor])
    comparar.registrar_cli(subcomandos, [comunes, motor])

    p_ocr = subcomando_cli(
        subcomandos, "ocr", parents=[comunes, motor, seleccion],
        help="run the pipeline and write the canonical JSON",
        description="Processes the document and writes the canonical JSON (the full Document with boxes, "
                    "confidences and diagnostics) to --json or stdout. With --summary it prints a table "
                    "per page; in that case the JSON is only emitted if --json was given (use '-' to "
                    "force it to stdout).")
    p_ocr.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    p_ocr.add_argument("--json", metavar="OUTPUT.json", default=None,
                       help="JSON output file ('-' = stdout)")
    opcion_claves_json(p_ocr)
    opcion_cli(p_ocr, "--resumen", action="store_true",
               help="per-page table: lines, mean confidence, origin and time")
    opcion_cli(p_ocr, "--codigos", action="store_true",
               help="read QR and barcodes (extra [codigos]; without zxing-cpp only QR via cv2) and leave "
                    "them in diagnostico['codigos'] of each page")
    opcion_cli(p_ocr, "--sellos", action="store_true",
               help="locate and read stamps (circular, oval, rectangular; arc or straight text) and leave "
                    "them in diagnostico['sellos'] of each page (they do not enter the main text)")
    opcion_cli(p_ocr, "--firmas-visuales", action="store_true",
               help="leave in diagnostico['firmas_visuales'] of each page the signature/stamp figures and, "
                    "for each signature label, whether there is a signature beside it (si/no/dudoso)")
    opcion_cli(p_ocr, "--casillas", action="store_true",
               help="detect checkboxes and their state (empty/checked/crossed) and leave them in "
                    "diagnostico['casillas'] of each page")
    opcion_cli(p_ocr, "--tablas", action="store_true",
               help="also extract the tables as records (level 3) and include them in the JSON ('tablas' "
                    "key per page); requires the layout_s + tabla_slanet models")
    p_ocr.add_argument("--formulas", action="store_true",
                       help="also read the math formulas (LaTeX, opt-in; ~1 s per formula); requires the "
                            "model: python -m legereocr.formulas.modelo")
    integridad.agregar_opciones_manifiesto(p_ocr)
    p_ocr.set_defaults(funcion=_cmd_ocr)

    p_lote = subcomando_cli(
        subcomandos, "lote", parents=[comunes, motor],
        help="OCR several files at once (one JSON per file)",
        description="Processes several PDFs or images spreading THEIR PAGES over the worker pool (many "
                    "single-page images use the whole pool, unlike launching 'legere ocr' one by one). "
                    "Writes <name>.json per file in --output; a file with an error does not stop the "
                    "others (exit code 1 at the end).")
    p_lote.add_argument("rutas", nargs="+", metavar="PATH", help="PDFs or images to process")
    opcion_cli(p_lote, "--salida", "-s", metavar="FOLDER", required=True,
               help="folder for the JSON files (created if missing)")
    opcion_claves_json(p_lote)
    opcion_cli(p_lote, "--tablas", action="store_true",
               help="also extract the tables (level 3; requires layout_s + tabla_slanet)")
    p_lote.set_defaults(funcion=_cmd_lote)

    p_pdf = subcomando_cli(
        subcomandos, "pdf", parents=[comunes, motor],
        help="generate the searchable PDF (faithful or presentable)",
        description="Generates a PDF with an invisible text layer over the original (if the input is an "
                    "image, the base PDF is built from it). Without -o the output is "
                    "<original>_buscable.pdf next to the original (if it exists, _2, _3, ... is added); "
                    "the original is never overwritten.")
    p_pdf.add_argument("ruta", metavar="PATH", help="original PDF or image")
    opcion_cli(p_pdf, "--salida", "-o", metavar="OUTPUT.pdf", default=None,
               help="path of the resulting searchable PDF")
    p_pdf.add_argument("--presentable", action="store_true",
                       help="rebuild every OCR page from the pipeline's corrected image (oriented, "
                            "deskewed, clean) instead of keeping the original pixels")
    p_pdf.add_argument("--mrc", action="store_true",
                       help="MRC-lite compression (requires --presentable): sharp 1-bit G4 ink mask + "
                            "aggressive JPEG background - much smaller scans")
    p_pdf.add_argument("--pdfa", action="store_true",
                       help="mark the PDF as PDF/A-2B (sRGB OutputIntent + XMP pdfaid; full conformance "
                            "is validated with veraPDF)")
    opcion_cli(p_pdf, "--transcrito", action="store_true",
               help="rebuild the document with ONLY real visible text (no image), like born-digital: bold "
                    "headings and level-3 table borders if models exist; not combinable with "
                    "--presentable/--mrc/--pdfa (base-14 font not embedded) and it does not keep "
                    "logos/signatures - for that, use the faithful mode")
    opcion_cli(p_pdf, "--indice-layout", action="store_true",
               help="bookmarks index with the PP-DocLayoutV3 network: more headings and better level, at "
                    "~1.5 s/page more; without the layout models it warns and behaves as without the "
                    "option (also LEGERE_PDF_INDICE_LAYOUT=1)")
    opcion_cli(p_pdf, "--descifrar", action="store_true",
               help="from an encrypted PDF (--password), write the output UNencrypted; by default it "
                    "stays encrypted like the source")
    integridad.agregar_opciones_manifiesto(p_pdf)
    p_pdf.set_defaults(funcion=_cmd_pdf)

    p_layout = subcomando_cli(
        subcomandos, "layout", parents=[comunes, motor, seleccion],
        help="print the text preserving the spatial layout",
        description="Projects the document onto a character grid that keeps the spatial position of the "
                    "text.")
    p_layout.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    p_layout.set_defaults(funcion=_cmd_layout)

    p_markdown = subcomando_cli(
        subcomandos, "markdown", parents=[comunes, motor, seleccion],
        help="print the document as semantic Markdown",
        description="Serializes the document with the relational layer: headings as #, flowing "
                    "paragraphs, lists, fields as **Label:** value and tables (Markdown if the tables "
                    "module provided structure; monospaced if not).")
    p_markdown.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_markdown, "--tablas", action="store_true",
               help="also extract the tables as records (level 3) and emit them as real Markdown tables; "
                    "requires the layout_s + tabla_slanet models")
    p_markdown.add_argument("--formulas", action="store_true",
                            help="also read the math formulas (LaTeX, opt-in; ~1 s per formula); "
                                 "requires the model: python -m legereocr.formulas.modelo")
    opcion_cli(p_markdown, "--sin-marginales", action="store_true",
               help="leave out headers, footers and page numbers (by the layout network when the page has its "
                    "regions, else by geometry); for readers who want only the body")
    opcion_cli(p_markdown, "--sin-figuras", action="store_true",
               help="leave out the text read inside images, charts and seals (needs the layout network's regions)")
    p_markdown.set_defaults(funcion=_cmd_markdown)

    p_estructura = subcomando_cli(
        subcomandos, "estructura", parents=[comunes, motor, seleccion],
        help="write the semantic JSON (blocks + fields)",
        description="Emits the semantic JSON of the relational layer: typed blocks, label/value fields "
                    "with boxes and confidence, and tables if the tables module provided them. Without "
                    "--json it goes to stdout.")
    p_estructura.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    p_estructura.add_argument("--json", metavar="OUTPUT.json", default=None,
                              help="JSON output file ('-' = stdout)")
    opcion_claves_json(p_estructura)
    opcion_cli(p_estructura, "--tablas", action="store_true",
               help="also extract the tables as records (level 3) under the \"tablas\" key; requires the "
                    "layout_s + tabla_slanet models")
    p_estructura.add_argument("--formulas", action="store_true",
                              help="also read the math formulas (LaTeX, opt-in; ~1 s per formula); "
                                   "requires the model: python -m legereocr.formulas.modelo")
    p_estructura.set_defaults(funcion=_cmd_estructura)

    p_hocr = subcomando_cli(
        subcomandos, "hocr", parents=[comunes, motor, seleccion],
        help="export the document as hOCR 1.2 (XHTML)",
        description="Exports the OCR result as hOCR 1.2 (XHTML with ocr_page/ocr_line/ocrx_word classes "
                    "and boxes in pixels of the corrected image). Without -o the hOCR goes to stdout.")
    p_hocr.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_hocr, "--salida", "-o", metavar="OUTPUT.hocr", default=None,
               help="output file (default: stdout)")
    p_hocr.set_defaults(funcion=_cmd_hocr)

    p_alto = subcomando_cli(
        subcomandos, "alto", parents=[comunes, motor, seleccion],
        help="export the document as ALTO v4 (XML)",
        description="Exports the OCR result as ALTO v4 (archival XML with TextBlock/TextLine/String and "
                    "measures in pixels of the corrected image). Without -o the XML goes to stdout.")
    p_alto.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_alto, "--salida", "-o", metavar="OUTPUT.xml", default=None,
               help="output file (default: stdout)")
    p_alto.set_defaults(funcion=_cmd_alto)

    p_tablas = subcomando_cli(
        subcomandos, "tablas", parents=[comunes, motor],
        help="extract the tables as records (Markdown, CSV or JSON)",
        description="Detects the tables of the page (PP-DocLayout: V3 or S, by profile), rebuilds their "
                    "structure (SLANet-plus), cross-checks it by consensus with the drawn lines (or the "
                    "native geometry of a PDF with a text layer), checks the totals by arithmetic and fills "
                    "the cells with the text ALREADY recognized by the pipeline - no re-OCR. The title row "
                    "of a table is printed above it, not as a header. stdout carries only the tables; the "
                    "metadata (page, region, confidence, uncertain) goes to stderr. Requires the table "
                    "models: python -m legereocr.motores.descarga layout_s tabla_slanet")
    p_tablas.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    formato = p_tablas.add_mutually_exclusive_group()
    formato.add_argument("--md", dest="formato", action="store_const",
                         const="md", help="Markdown tables (default)")
    formato.add_argument("--csv", dest="formato", action="store_const",
                         const="csv", help="CSV (headers + data rows)")
    formato.add_argument("--json", dest="formato", action="store_const",
                         const="json", help="full JSON (region, cells, confidences, records, uncertain)")
    opcion_claves_json(p_tablas)
    opcion_cli(p_tablas, "--pagina", type=int, default=None, metavar="N",
               help="process only page N (1-based)")
    p_tablas.set_defaults(funcion=_cmd_tablas, formato="md")

    p_excel = subcomando_cli(
        subcomandos, "excel", parents=[comunes, motor],
        help="export the tables to a faithful .xlsx workbook",
        description="Detects the tables (PP-DocLayout-S + SLANet-plus, consensus with the drawn lines or the "
                    "native geometry, arithmetic check), fills them with the text ALREADY recognized by the "
                    "pipeline (no re-OCR) and writes an .xlsx with one sheet per table (the label/value "
                    "pairs of a form go to the 'Campos' sheet, not to a table sheet): spans become real "
                    "merged cells, headers are bold, the table title goes in the index and uncertain "
                    "tables are marked. "
                    "Needs openpyxl (pip install openpyxl, extra excel) and the table models (python -m "
                    "legereocr.motores.descarga layout_s tabla_slanet).")
    p_excel.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_excel, "--salida", "-o", metavar="OUTPUT.xlsx", default=None,
               help=".xlsx output file (default: next to the original with the .xlsx extension)")
    opcion_cli(p_excel, "--pagina", type=int, default=None, metavar="N",
               help="process only page N (1-based)")
    integridad.agregar_opciones_manifiesto(p_excel)
    p_excel.set_defaults(funcion=_cmd_excel)

    p_word = subcomando_cli(
        subcomandos, "word", parents=[comunes, motor],
        help="rebuild the document as an editable Word .docx (native tables)",
        description="Turns the scan back into something like its original Word: running text as "
                    "paragraphs and boxes/tables as NATIVE Word TABLES (cells rebuilt from the real "
                    "lines), with figures as images. Needs python-docx (pip install python-docx, extra word) "
                    "and, for tables/figures, the layout models.")
    p_word.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_word, "--salida", "-o", metavar="OUTPUT.docx", default=None,
               help=".docx file (default: next to the original)")
    integridad.agregar_opciones_manifiesto(p_word)
    p_word.set_defaults(funcion=_cmd_word)

    p_svg = subcomando_cli(
        subcomandos, "svg", parents=[comunes, motor],
        help="vector output: SVG (or vector PDF) with the letters traced, not pasted",
        description="Traces the photo or scan into Bezier curves (subpixel, with corners) and writes an SVG per page "
                    "(or a vector PDF with --pdf). Modes: calco (everything traced), calco_buscable (traced + "
                    "invisible selectable OCR text) and mixto (visible OCR text + tracing of what is not text). "
                    "It is one more way to return the result, not a reading step. Without -o the output goes "
                    "next to the original (.svg, or _vectorial.pdf).")
    p_svg.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    opcion_cli(p_svg, "--salida", "-o", metavar="OUTPUT", default=None, help="output file (.svg, or .pdf with --pdf)")
    opcion_cli(p_svg, "--modo", choices=["calco", "calco_buscable", "mixto"], default="calco_buscable",
               help="calco | calco_buscable (default) | mixto")
    p_svg.add_argument("--pdf", action="store_true", help="write a vector PDF instead of an SVG")
    opcion_cli(p_svg, "--tol", type=float, default=0.1,
               help="curve tolerance in image px (default 0.1; larger deforms small letters)")
    opcion_cli(p_svg, "--niveles", choices=["global", "rejilla", "linea", "palabra", "mapa_linea"], default="rejilla",
               help="where the paper/ink level comes from (default rejilla)")
    opcion_cli(p_svg, "--relleno", choices=["medido", "pura"], default="medido",
               help="medido: colour measured in the photo; pura: normalised ink (black) on white paper")
    opcion_cli(p_svg, "--pre", default=None, metavar="PREP",
               help="preparation before tracing: niveles | rescate:<recipe> (default none)")
    opcion_cli(p_svg, "--calibrar-nivel", action="store_true",
               help="recalibrate the 50%% edge level after --pre (compensates non-linear curves)")
    opcion_cli(p_svg, "--ruido", choices=["off", "auto"], default="off",
               help="auto: drop ink specks OUTSIDE the OCR boxes (cheaper on textured photos; text untouched)")
    opcion_cli(p_svg, "--reducir", nargs="?", const="auto", default="off", metavar="auto|autoN|F",
               help="trace at lower resolution when the letters are big (auto = x-height 12 px; autoN; or a factor 0.1-1)")
    opcion_cli(p_svg, "--precision", type=int, choices=[1, 2], default=2,
               help="decimals of the SVG coordinates (1 = lighter file)")
    integridad.agregar_opciones_manifiesto(p_svg)
    p_svg.set_defaults(funcion=_cmd_svg)

    p_segmentos = subcomando_cli(
        subcomandos, "segmentos", parents=[comunes, motor],
        help="list the translatable segments (JSON) to translate with whatever you like",
        description="Translation hook (no model): paragraphs, headings, table cells and footers with a "
                    "stable id, text and box, and the spans that are NOT translated (numbers, amounts, "
                    "dates, codes, emails, URLs). They are translated outside Legere and 'legere "
                    "reinsert' builds the outputs.")
    p_segmentos.add_argument("ruta", metavar="PATH", help="PDF or image to process")
    p_segmentos.add_argument("--json", metavar="OUTPUT.json", default=None,
                             help="JSON output file ('-' or absent = stdout)")
    opcion_claves_json(p_segmentos)
    p_segmentos.set_defaults(funcion=_cmd_segmentos)

    p_reinsertar = subcomando_cli(
        subcomandos, "reinsertar", parents=[comunes, motor],
        help="put the translations back and write md / json / docx / transcribed pdf with the layout",
        description="Reads a JSON {id: text} (or the 'segments' list with the translated text), analyzes "
                    "PATH again and writes the output according to the extension of -o (.md, .json, "
                    ".docx, .pdf). In the PDF the font shrinks if the text does not fit. Warns on stderr "
                    "if a 'do not translate' span changed.")
    p_reinsertar.add_argument("ruta", metavar="PATH", help="original PDF or image")
    p_reinsertar.add_argument("traducciones", metavar="TRANSLATIONS.json",
                              help="JSON {id: translated text}")
    opcion_cli(p_reinsertar, "--salida", "-o", metavar="OUTPUT", required=True,
               help="output file (.md, .json, .docx or .pdf)")
    p_reinsertar.set_defaults(funcion=_cmd_reinsertar)

    p_traducir = subcomando_cli(
        subcomandos, "traducir", parents=[comunes, motor],
        help="translate the document es<->en locally (extra 'traducir') and write md / json / docx / pdf with the layout",
        description="OCR + segments + local translation with Opus-MT tc-big on ONNX Runtime (no torch) + "
                    "reinsertion. Numbers, amounts, dates and codes are protected: if a figure does not come "
                    "out identical, the segment is left untranslated (with a warning). Needs the translation "
                    "models (docs/TRADUCCION.md).")
    p_traducir.add_argument("ruta", metavar="PATH", help="PDF or image to translate")
    opcion_cli(p_traducir, "--salida", "-o", metavar="OUTPUT", required=True,
               help="output file (.md, .json, .docx or .pdf)")
    opcion_cli(p_traducir, "--a", default="en", metavar="LANG", help="target language: en (default) or es")
    opcion_cli(p_traducir, "--de", default=None, metavar="LANG",
               help="source language (default: the opposite of the target)")
    opcion_cli(p_traducir, "--glosario", metavar="GLOSSARY.json", default=None,
               help="JSON {source: target} of fixed terms (protected like figures)")
    opcion_cli(p_traducir, "--glosario-legal", action="store_true",
               help="add the state-procurement glossary of the es-legal domain (en->es only)")
    p_traducir.add_argument("--precision", choices=["int8", "fp32"], default="int8",
                            help="translator weights: int8 (default) or fp32")
    p_traducir.add_argument("--beam", type=int, default=4, metavar="N", help="beam width (4 by default; 1 = greedy)")
    opcion_cli(p_traducir, "--modelos-traduccion", metavar="DIR", default=None,
               help="root with traduccion/<pair>/ (default: that of --models)")
    p_traducir.set_defaults(funcion=_cmd_traducir)

    p_mejorar = subcomando_cli(
        subcomandos, "mejorar", parents=[comunes, seleccion],
        help="enhance the image WITHOUT OCR (deskew, contrast, background, noise)",
        description="Applies to every page the fine deskew and the recipes its diagnosis asks for (noise, "
                    "shadow, contrast, brightness, blur). It uses no OCR models and does not rotate "
                    "90/180/270. A clean page comes out intact. Without -o: <original>_mejorada.<ext> (a "
                    "PDF input produces an image PDF).")
    p_mejorar.add_argument("ruta", metavar="PATH", help="PDF or image to enhance")
    opcion_cli(p_mejorar, "--salida", "-o", metavar="OUTPUT", default=None,
               help=".pdf or image (.png/.tif/...); several pages to an image are numbered name-001.ext")
    p_mejorar.add_argument("--password", metavar="PASSWORD", default=None,
                           help="password of an encrypted PDF")
    p_mejorar.set_defaults(funcion=_cmd_mejorar)

    integridad.registrar(subcomandos, comunes, motor, seleccion)
    cli_anonimizar.registrar(subcomandos, comunes, motor)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del script ``legere``; devuelve el código de salida."""
    _configurar_salida_utf8()
    parser = construir_parser()
    args = parser.parse_args(argv)
    funcion = getattr(args, "funcion", None)
    if funcion is None:
        parser.print_help()
        return CODIGO_OK
    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                            format="%(levelname)s %(name)s: %(message)s")
    try:
        return funcion(args)
    except ErrorUso as exc:
        print(f"legere: error: {exc}", file=sys.stderr)
        return CODIGO_USO
    except KeyboardInterrupt:
        print("legere: interrumpido por el usuario", file=sys.stderr)
        return 130
    except Exception as exc:  # IngestaError, ModelosFaltantesError, ORT, pikepdf...
        if getattr(args, "verbose", False):
            _log.exception("fallo de procesamiento")
        nombre = "" if type(exc) in (IngestaError, ImportError) else f"{type(exc).__name__}: "
        ruta = getattr(args, "ruta", None)
        if type(exc) is IngestaError and isinstance(ruta, str) and Path(ruta).is_dir():
            exc = IngestaError(f"'{ruta}' es una carpeta, no un archivo (pase un PDF o una imagen)")
        print(f"legere: error: {nombre}{exc}", file=sys.stderr)
        return CODIGO_PROCESO


def _main_paquete(argv: list[str] | None = None) -> int:
    """Script ``legereocr`` (el nombre del paquete): ``legereocr mcp ...`` abre el servidor MCP; lo demás es ``legere``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["mcp"]:
        from legereocr.servicio.mcp_stdio import main as main_mcp
        return main_mcp(argv[1:])
    return main(argv)


if __name__ == "__main__":
    sys.exit(main())
