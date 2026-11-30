"""Detección de firmas digitales en un PDF (sin validar criptografía).

Una firma PDF (``/Sig``) protege los bytes indicados en ``/ByteRange``. Cualquier salida de Legere
que REESCRIBE el PDF (buscable, presentable, MRC, transcrito) cambia esos bytes e invalida la firma
sin aviso; este módulo la detecta en la ingesta para poder avisar. Solo detecta y describe: validar
la cadena de certificados es otra tarea (extra opcional, no incluido).

Entrada hostil: el PDF no es de fiar. Se camina el árbol de campos con tope de nodos y profundidad
y registro de visitados (ciclos), ``/ByteRange`` se valida contra el tamaño REAL del archivo (jamás
se lee en un offset declarado), ``/Contents`` no se decodifica y cualquier fallo del parser degrada a
un resultado con ``error`` en vez de lanzar. No se reportan nombres de firmantes ni otros datos
personales del certificado.
"""

from __future__ import annotations

import itertools
import logging
import warnings
from pathlib import Path

from .. import limites

_log = logging.getLogger("legereocr.ingesta.firmas")

MAX_NODOS_CAMPOS = 5000        # tope de campos de formulario recorridos
MAX_PROFUNDIDAD_CAMPOS = 32    # tope de anidamiento /Kids
MAX_FIRMAS_REPORTADAS = 50     # detalle por firma; el conteo total sí es exacto
TOLERANCIA_FINAL = 4           # bytes tras el último rango firmado que no cuentan como revisión nueva
_PISTA = b"/ByteRange"


class FirmaInvalidadaWarning(UserWarning):
    """La salida reescribe un PDF firmado: la firma digital original dejará de ser válida."""


def _a_entero(valor) -> int | None:
    try:
        n = int(valor)
    except (TypeError, ValueError, OverflowError):
        return None
    return n


def _rangos(brango, tam_archivo: int) -> tuple[bool, int | None]:
    """``(válido, fin del último rango)`` de un ``/ByteRange`` contra el tamaño real del archivo."""
    try:
        if brango is None or len(brango) < 4 or len(brango) % 2 or len(brango) > 16:
            return False, None
        nums = [_a_entero(v) for v in brango]
    except Exception:
        return False, None
    if any(n is None or n < 0 for n in nums):
        return False, None
    previo_fin = 0
    for i in range(0, len(nums), 2):
        inicio, largo = nums[i], nums[i + 1]
        if (i == 0 and inicio != 0) or inicio < previo_fin:
            return False, None
        previo_fin = inicio + largo
        if previo_fin > tam_archivo:
            return False, None
    return True, previo_fin


def _contar_pista(ruta: Path) -> int:
    """Ocurrencias de ``/ByteRange`` en los bytes crudos (lectura por bloques, solapados)."""
    n = 0
    cola = b""
    try:
        with open(ruta, "rb") as f:
            while True:
                bloque = f.read(1 << 20)
                if not bloque:
                    break
                datos = cola + bloque
                n += datos.count(_PISTA)
                cola = datos[-(len(_PISTA) - 1):]   # más corta que la pista: nunca se cuenta dos veces
    except OSError:
        return 0
    return n


def _campos_firma(raiz) -> tuple[list, int]:
    """``(valores /V de campos /Sig firmados, cantidad de campos /Sig sin firmar)`` del /AcroForm."""
    firmados: list = []
    vacios = 0
    try:
        acro = raiz.get("/AcroForm")
        campos = acro.get("/Fields") if acro is not None else None
    except Exception:
        return firmados, vacios
    if campos is None:
        return firmados, vacios
    visitados: set = set()
    pila = [(c, 0, None) for c in itertools.islice(campos, MAX_NODOS_CAMPOS)]   # sin materializar un /Fields enorme
    nodos = 0
    while pila and nodos < MAX_NODOS_CAMPOS:
        nodo, prof, tipo_padre = pila.pop()
        nodos += 1
        try:
            clave = nodo.objgen
            if clave != (0, 0):
                if clave in visitados:
                    continue
                visitados.add(clave)
            tipo = nodo.get("/FT", tipo_padre)
            hijos = nodo.get("/Kids")
            if hijos is not None and prof < MAX_PROFUNDIDAD_CAMPOS:
                for h in itertools.islice(hijos, MAX_NODOS_CAMPOS):
                    pila.append((h, prof + 1, tipo))
            if str(tipo) == "/Sig":
                valor = nodo.get("/V")
                if valor is None:
                    vacios += 1
                else:
                    firmados.append(valor)
        except Exception:
            continue
    return firmados, vacios


def _docmdp(raiz) -> int | None:
    """Nivel P (1, 2 o 3) de la firma de certificación (``/Perms /DocMDP``), o None si no hay."""
    try:
        perms = raiz.get("/Perms")
        sig = perms.get("/DocMDP") if perms is not None else None
        if sig is None:
            return None
        for ref in list(sig.get("/Reference") or [])[:4]:
            if str(ref.get("/TransformMethod")) == "/DocMDP":
                p = _a_entero(ref.get("/TransformParams").get("/P"))
                if p in (1, 2, 3):
                    return p
        return 2          # DocMDP declarado sin /P legible: el valor por defecto de la especificación
    except Exception:
        return None


def _describir(valor, tam_archivo: int) -> dict:
    ok, fin = False, None
    info: dict = {}
    try:
        ok, fin = _rangos(valor.get("/ByteRange"), tam_archivo)
        sub = valor.get("/SubFilter")
        info["subfiltro"] = str(sub)[1:] if sub is not None else None
        info["fecha_declarada"] = str(valor.get("/M"))[:32] if valor.get("/M") is not None else None
        cont = valor.get("/Contents")
        n_cont = len(bytes(cont)) if cont is not None else 0
        info["tiene_contenido"] = n_cont > 0
        # ISO 32000: el rango cubre TODO el archivo salvo el valor de la firma (<hex>, 2 n + 2 bytes). Un hueco
        # mayor deja bytes sin firmar dentro de un rango «válido» (envoltura de firma); solo aritmética.
        rango = valor.get("/ByteRange")
        info["bytes_fuera_de_la_firma"] = None
        if ok and n_cont and len(rango) == 4:
            hueco = _a_entero(rango[2]) - _a_entero(rango[0]) - _a_entero(rango[1])
            info["bytes_fuera_de_la_firma"] = hueco - (2 * n_cont + 2)
            ok = info["bytes_fuera_de_la_firma"] == 0
        elif ok and len(rango) != 4:
            ok = False                     # más de un hueco: partes del archivo fuera de la firma
    except Exception:
        info.setdefault("tiene_contenido", False)
    info["byte_range_valido"] = ok
    if ok and fin is not None:
        info["cubre_hasta_el_final"] = tam_archivo - fin <= TOLERANCIA_FINAL
    else:
        info["cubre_hasta_el_final"] = None
    return info


def detectar_firmas(ruta: str | Path, password: str | None = None) -> dict:
    """Describe las firmas digitales de un PDF. Nunca lanza por un PDF raro.

    Claves: ``firmado`` (bool), ``n_firmas``, ``certificacion`` (hay ``/DocMDP``), ``nivel_docmdp``
    (1 sin cambios, 2 relleno de formularios, 3 + anotaciones), ``campos_firma_vacios``, ``firmas``
    (detalle: ``subfiltro``, ``byte_range_valido`` (estructural: dentro del archivo y sin más hueco que el
    ``/Contents``; NO es validez criptográfica), ``bytes_fuera_de_la_firma``, ``cubre_hasta_el_final``, ``tiene_contenido``,
    ``fecha_declarada``), ``revisiones_posteriores`` (hay bytes añadidos tras la última firma),
    ``deteccion`` (``"estructura"`` o ``"bytes"``: solo se hallaron indicios sin estructura) y, si el
    parser falló, ``error``.
    """
    ruta = Path(ruta)
    resultado: dict = {"firmado": False, "n_firmas": 0, "certificacion": False, "nivel_docmdp": None,
                       "campos_firma_vacios": 0, "firmas": [], "revisiones_posteriores": False}
    try:
        tam = ruta.stat().st_size
        limites.verificar_bytes(tam, origen=f"archivo '{ruta}'")
    except Exception as exc:
        resultado["error"] = f"{type(exc).__name__}: {exc}"
        return resultado
    firmados: list = []
    pdf = None
    try:
        import pikepdf

        from .estructura import verificar
        verificar(ruta)
        # sin empujar atributos heredados: getAllPages de QPDF recorre las anotaciones de todo el documento
        from .pdf import abrir_pikepdf
        pdf = abrir_pikepdf(ruta, password, inherit_page_attributes=False)
        firmados, vacios = _campos_firma(pdf.Root)
        resultado["campos_firma_vacios"] = vacios
        nivel = _docmdp(pdf.Root)
        if nivel is not None:
            resultado["certificacion"], resultado["nivel_docmdp"] = True, nivel
        detalle = [_describir(v, tam) for v in firmados[:MAX_FIRMAS_REPORTADAS]]
        resultado["firmas"] = detalle
        resultado["n_firmas"] = len(firmados)
        resultado["revisiones_posteriores"] = any(
            d.get("cubre_hasta_el_final") is False for d in detalle)
    except Exception as exc:
        resultado["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    finally:
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass
    if resultado["n_firmas"]:
        resultado["firmado"] = True
        resultado["deteccion"] = "estructura"
    else:
        # un firmado cuya estructura no se pudo recorrer (/AcroForm roto, fuera del formulario)
        pistas = _contar_pista(ruta)
        if pistas:
            resultado["firmado"] = True
            resultado["deteccion"] = "bytes"
            resultado["n_firmas"] = pistas
    return resultado


def anotar_documento(doc, ruta: str | Path, password: str | None = None,
                     reescribe: bool = False) -> dict | None:
    """Deja ``doc.diagnostico["firmas"]`` si ``ruta`` es un PDF firmado y avisa si la salida lo reescribe.

    ``reescribe``: la salida que se está produciendo reescribe el PDF y por tanto invalida la firma
    (``warnings.warn`` con ``FirmaInvalidadaWarning`` + log, y ``invalida_al_reescribir`` en el campo).
    Un PDF sin firmas no deja nada en el diagnóstico. Nunca lanza.
    """
    try:
        if Path(ruta).suffix.lower() != ".pdf":
            return None
        info = detectar_firmas(ruta, password)
        if not info.get("firmado"):
            return None
        info["invalida_al_reescribir"] = bool(reescribe)
        doc.diagnostico["firmas"] = info
        if reescribe:
            msg = (f"el PDF de origen está firmado digitalmente ({info['n_firmas']} firma"
                   f"{'s' if info['n_firmas'] != 1 else ''}"
                   f"{', con certificación DocMDP' if info.get('certificacion') else ''}) y esta salida "
                   "lo reescribe: la firma dejará de ser válida. Conserve el original firmado")
            _log.warning(msg)
            warnings.warn(msg, FirmaInvalidadaWarning, stacklevel=3)
        return info
    except Exception as exc:                       # informativo: jamás tumba el análisis
        _log.debug("detección de firmas omitida: %s", exc)
        return None
