"""Registro de paquetes de dominio enchufables.

El núcleo de LegereOCR NO asume dominio: el pipeline (detección, reconocimiento,
orden, salidas) es de propósito general y este paquete es el punto de extensión
para conocimiento específico (legal colombiano, facturas, médico, ...). El
núcleo solo importa este paquete PEREZOSO y SOLO si se pide ``dominio=``:
sin él, ningún léxico, LM ni validador de dominio toca el motor (los
artefactos de un dominio en disco NO cambian el comportamiento por defecto).
``Legere(dominio=...)`` adopta lo que el paquete aporta al motor por las
ranuras GENÉRICAS — ``hotwords()`` y ``rutas_lm()`` —; el resto del paquete
(validadores, corrector, ``extraer_hotwords``) se consume desde fuera del
pipeline (capa relacional).

Contrato de un paquete de dominio (lo que su módulo DEBE exportar):

- ``NOMBRE: str`` — nombre canónico con el que está registrado ("es-legal").
- ``hotwords() -> list[str]`` — términos base del dominio para el *hotword
  boosting* de la decodificación (funcionan incluso sin KenLM).
  ``Legere(dominio=...)`` los suma a los hotwords de la instancia.
- ``extraer_hotwords(texto: str) -> list[str]`` — entidades sacadas de un texto
  YA leído (nombres propios repetidos, números de contrato) para retroalimentar
  las páginas siguientes del mismo documento.
- ``corregir_campo(tipo: str, texto: str) -> Correccion`` — corrección de
  confusiones OCR reversibles DENTRO de un tipo de campo conocido; solo
  devuelve texto corregido si el resultado VALIDA. Jamás toca texto libre.
  ``Correccion`` es el tipo COMPARTIDO definido aquí (todos los dominios
  devuelven el mismo): ``texto`` (corregido o el original), ``valido``,
  ``corregido`` y ``valor`` (canónico si el tipo parsea; si no, ``None``).
- ``VALIDADORES: dict[str, Callable[[str], object]]`` — tipo de campo →
  validador puro. Truthy = válido; los que parsean devuelven el valor canónico
  (fecha → ``datetime.date``, monto → número) o ``None``/``False`` si no vale.

Y lo que PUEDE exportar (opcional; el consumidor sondea con ``getattr``):

- ``rutas_lm(modelos_dir) -> tuple[str | None, str | None]`` — rutas
  ``(lm, unigramas)`` del KenLM del dominio bajo esa carpeta de modelos, o
  ``(None, None)`` si los artefactos no están instalados. SOLO rutas (jamás
  carga el .bin): es la vía por la que ``Legere(dominio=...)`` llena
  ``Perfil.lm_ruta``/``lm_unigramas`` — la ÚNICA forma de que el LM de un
  dominio entre al motor sin pedirlo explícito (``lm_ruta=``/``LEGERE_LM``).
  Un dominio sin LM simplemente no lo exporta.

- ``tipo_de_etiqueta(etiqueta: str) -> str | None`` — tipo de campo (clave de
  ``VALIDADORES``) que corresponde a la etiqueta de un formulario, o ``None``.
  Es lo que permite a ``Legere(dominio=...)`` validar/corregir los ``campos``
  de la capa relacional (``aplicar_a_documento``).

- ``glosario_traduccion(origen, destino) -> dict`` — glosario de términos del dominio para ``Legere.traducir``
  (origen -> destino, o origen -> (destino, género)). Un dominio sin glosario simplemente no lo exporta.

Un paquete puede exportar más cosas (validadores con nombre propio, constantes),
pero ese mínimo es lo que el resto de la librería tiene derecho a esperar.

Uso::

    from legereocr import dominios
    es_legal = dominios.obtener("es-legal")   # módulo del dominio
    es_legal.VALIDADORES["nit"]("901.234.567-7")
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from importlib import metadata

_log = logging.getLogger(__name__)

GRUPO_ENTRY_POINTS = "legereocr.dominios"

# Nombre canónico → módulo (ruta importable, import perezoso) o módulo ya cargado.
_REGISTRO: dict = {
    "es-legal": "legereocr.dominios.es_legal",
}
_EP_CARGADOS = False


def _clave(nombre) -> str:
    return str(nombre).strip().lower().replace("_", "-")


def registrar(nombre: str, modulo, *, reemplazar: bool = False) -> str:
    """Registra un paquete de dominio propio sin editar Legere.

    ``modulo``: ruta importable ("mi_paquete.dominio", se importa perezoso) o el
    módulo mismo; debe cumplir el contrato descrito arriba. Devuelve el nombre
    canónico. Un nombre ya registrado lanza ``ValueError`` salvo ``reemplazar=True``.
    También se puede publicar con un entry point del grupo ``legereocr.dominios``
    (``nombre = "paquete.modulo"``) y se descubre solo.
    """
    clave = _clave(nombre)
    if not clave:
        raise ValueError("el nombre del dominio no puede estar vacío")
    if not isinstance(modulo, str) and not hasattr(modulo, "VALIDADORES"):
        raise TypeError("modulo debe ser una ruta importable o un módulo de dominio")
    if clave in _REGISTRO and not reemplazar:
        raise ValueError(f"el dominio {clave!r} ya está registrado "
                         "(use reemplazar=True para sustituirlo)")
    _REGISTRO[clave] = modulo
    return clave


def _cargar_entry_points() -> None:
    """Descubre (una vez) los dominios publicados por paquetes externos."""
    global _EP_CARGADOS
    if _EP_CARGADOS:
        return
    _EP_CARGADOS = True
    try:
        eps = metadata.entry_points(group=GRUPO_ENTRY_POINTS)
    except Exception as exc:  # entorno sin metadata legible: no tumba el núcleo
        _log.warning("no se pudieron leer los entry points de dominios: %s", exc)
        return
    for ep in eps:
        clave = _clave(ep.name)
        if clave in _REGISTRO:
            continue   # los registrados explícitamente (y es-legal) mandan
        _REGISTRO[clave] = ep.value.split(":")[0].strip()


def disponibles() -> tuple[str, ...]:
    """Nombres canónicos de los dominios registrados (incluye entry points)."""
    _cargar_entry_points()
    return tuple(sorted(_REGISTRO))


def __getattr__(nombre):   # DISPONIBLES dinámico (compatibilidad)
    if nombre == "DISPONIBLES":
        return disponibles()
    raise AttributeError(nombre)


@dataclass(frozen=True)
class Correccion:
    """Resultado de ``corregir_campo`` (tipo compartido por todos los dominios).

    ``texto``: el texto corregido si la corrección validó; si no, el ORIGINAL
    intacto (el corrector jamás entrega un texto alterado que no valide).
    ``valido``: si ``texto`` pasa el validador del tipo de campo.
    ``corregido``: si ``texto`` difiere del original (solo puede ser True
    cuando ``valido`` también lo es).
    ``valor``: valor canónico cuando el tipo parsea (``datetime.date`` para
    fechas, ``int``/``float`` para montos); ``None`` para tipos cuya validez
    es booleana (NIT, CDP/RP) o cuando ``valido`` es False.
    """

    texto: str
    valido: bool
    corregido: bool
    valor: object | None = None


def normalizar(nombre: str) -> str:
    """Nombre canónico del dominio ("es_legal" → "es-legal"); ``ValueError`` si no existe."""
    clave = _clave(nombre)
    if clave not in _REGISTRO:
        _cargar_entry_points()
    if clave not in _REGISTRO:
        raise ValueError(
            f"dominio desconocido: {nombre!r}. Disponibles: {list(disponibles())}")
    return clave


def obtener(nombre: str):
    """Devuelve el MÓDULO del dominio registrado bajo ``nombre`` (ver contrato arriba).

    Acepta el nombre con guion o guion bajo, en cualquier caja. Un nombre no
    registrado lanza ``ValueError`` con la lista de disponibles.
    """
    destino = _REGISTRO[normalizar(nombre)]
    return importlib.import_module(destino) if isinstance(destino, str) else destino


def aplicar_a_campos(campos, paquete) -> int:
    """Valida (y corrige si el validador lo confirma) los ``Campo`` con el dominio.

    Solo toca campos cuya etiqueta el dominio reconoce (``tipo_de_etiqueta``) y
    solo cambia ``valor`` cuando ``corregir_campo`` devuelve un texto que VALIDA;
    el texto leído queda en ``valor_original`` y ``corregido=True``. Nunca lanza
    por un campo: ante un error del dominio lo deja intacto. Devuelve cuántos
    campos se corrigieron.
    """
    tipo_de = getattr(paquete, "tipo_de_etiqueta", None)
    corregir = getattr(paquete, "corregir_campo", None)
    if not callable(tipo_de) or not callable(corregir):
        return 0
    corregidos = 0
    for campo in campos:
        try:
            tipo = tipo_de(campo.etiqueta)
            if tipo is None:
                continue
            res = corregir(tipo, campo.valor)
        except Exception as exc:
            _log.debug("dominio: campo omitido (%s)", exc)
            continue
        campo.tipo = tipo
        campo.valido = bool(res.valido)
        if res.valido and res.corregido:
            campo.valor_original = campo.valor
            campo.valor = res.texto
            campo.corregido = True
            corregidos += 1
    return corregidos


def aplicar_a_documento(doc, nombre: str) -> int:
    """``aplicar_a_campos`` sobre todas las páginas de un ``Documento``."""
    paquete = obtener(nombre)
    return sum(aplicar_a_campos(p.campos, paquete) for p in doc.paginas)
