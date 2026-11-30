"""Servicio HTTP de LegereOCR (Starlette + uvicorn; extra ``[servicio]``).

Rutas (todas menos ``/salud`` exigen el token si está configurado):

- ``POST /v1/trabajos?tipo=...``: cuerpo = bytes del documento; 202 con el id.
- ``GET /v1/trabajos/{id}``, ``GET /v1/trabajos/{id}/resultado``, ``DELETE /v1/trabajos/{id}``.
- ``POST /v1/sincrono/{tipo}``: lo mismo, esperando el resultado (hasta ``sinc_paginas`` páginas).
- ``POST /v1/lotes`` (JSON con los documentos en base64) y ``GET /v1/lotes/{id}``.
- ``GET /salud`` (público) y ``GET /metricas`` (texto de Prometheus).

``Idempotency-Key`` (opcional, en ``POST /v1/trabajos`` y ``POST /v1/lotes``): un reintento con la misma clave y la
misma petición devuelve el trabajo (o lote) de entonces con ``Idempotent-Replayed: true``; con otra petición, 422. La
clave vale solo para el mismo cliente (su IPv4 o /64, como el limitador de tasa) y caduca con sus trabajos.

``tipo``: texto, ocr, estructura, markdown, pdf, word, excel o ubicar. Solo se reciben bytes:
el servicio nunca abre una ruta que mande el cliente.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import ipaddress
import itertools
import json
import logging
import re
import time
import unicodedata
from contextlib import asynccontextmanager
from functools import wraps
from pathlib import Path

import anyio
from starlette.applications import Starlette
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from legereocr._ingles import (HTTP_CABECERA_CLAVES, HTTP_LOTE, HTTP_PARAMETROS, VALORES_TIPO_VALOR, modo_es,
                               tipo_servicio_es, traducir_claves, unir_nombres)
from legereocr.servicio.cola import (AlmacenamientoLleno, ClaveReusada, ColaLlena, Gestor,
                                     ServicioApagandose, Trabajo)
from legereocr.servicio.config import Configuracion, avisos_despliegue
from legereocr.servicio.trabajador import detectar_extension

_log = logging.getLogger("legereocr.servicio")

TIPOS = ("texto", "ocr", "estructura", "markdown", "pdf", "word", "excel", "ubicar")
BINARIOS = ("pdf", "word", "excel")
MODOS_PDF = ("fiel", "presentable")
TIPOS_VALOR = tuple(VALORES_TIPO_VALOR.values())   # = anclaje.TIPOS (la prueba lo vigila)
_PARAMETROS = {"tipo", "paginas", "tablas", "modo", "transcrito", "valor", "tipo_valor", "umbral", "nombre", "sin_marginales", "sin_figuras"}
CABECERAS = (
    ("x-content-type-options", "nosniff"),
    ("cache-control", "no-store"),
    ("content-security-policy", "default-src 'none'; frame-ancestors 'none'"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "no-referrer"),
    ("cross-origin-resource-policy", "same-origin"),
)
TROZO = 256 * 1024


class Rechazo(Exception):
    def __init__(self, http: int, codigo: str, mensaje: str, cabeceras: dict | None = None):
        super().__init__(mensaje)
        self.http, self.codigo, self.cabeceras = http, codigo, cabeceras or {}


def _pide_en(cabeceras) -> bool:
    """¿Pide la petición las claves JSON en inglés? Opt-in con la cabecera ``X-Legere-Keys: en``."""
    return cabeceras.get(HTTP_CABECERA_CLAVES, "").strip().lower() == "en"


def _claves(datos, en: bool):
    return traducir_claves(datos, "en") if en else datos


def _json(datos, en: bool = False, **kw) -> JSONResponse:
    return JSONResponse(_claves(datos, en), **kw)


def _error(http: int, codigo: str, mensaje: str, cabeceras: dict | None = None, en: bool = False) -> JSONResponse:
    return _json({"error": {"codigo": codigo, "mensaje": mensaje}}, en, status_code=http, headers=cabeceras)


def _duplicado(exc: ValueError) -> "Rechazo":
    return Rechazo(400, "parametro_duplicado", str(exc))


def _manejar(fn):
    """Traduce rechazos y estados del gestor a respuestas JSON (sin trazas internas)."""
    @wraps(fn)
    async def envoltura(request: Request):
        request.state.en = en = _pide_en(request.headers)
        crudo = request.headers.get(HTTP_CABECERA_CLAVES)
        if crudo is not None and crudo.strip().lower() not in ("en", "es"):
            return _error(400, "parametro_invalido", "X-Legere-Keys debe ser en o es", en=en)
        try:
            return await fn(request)
        except Rechazo as r:
            return _error(r.http, r.codigo, str(r), r.cabeceras, en)
        except ColaLlena:
            return _error(429, "cola_llena", "la cola está llena; reintente más tarde", {"Retry-After": "2"}, en)
        except ServicioApagandose:
            return _error(503, "apagando", "el servicio se está apagando", en=en)
        except AlmacenamientoLleno:
            return _error(507, "almacenamiento_lleno", "no queda espacio temporal; reintente más tarde",
                          {"Retry-After": "10"}, en)
        except ClaveReusada:
            return _error(422, "clave_reusada", "la Idempotency-Key ya se usó con otra petición", en=en)
        except ClientDisconnect:
            return Response(status_code=400)
    return envoltura


_CLAVE_IDEM = re.compile(r"[\x20-\x7e]{1,255}")
REPETIDA = {"idempotent-replayed": "true"}


def _clave_idempotencia(request: Request) -> str | None:
    """``Idempotency-Key`` (con o sin comillas): 1 a 255 caracteres ASCII imprimibles. Se valida ANTES del cuerpo."""
    crudo = request.headers.get("idempotency-key")
    if crudo is None:
        return None
    valor = crudo.strip()
    if len(valor) >= 2 and valor[0] == valor[-1] == '"':
        valor = valor[1:-1]
    if not _CLAVE_IDEM.fullmatch(valor):
        raise Rechazo(400, "clave_invalida", "Idempotency-Key debe tener de 1 a 255 caracteres ASCII imprimibles")
    return valor


def _cliente(request: Request) -> str:
    """Quién sube: la misma clave que el limitador de tasa (la conexión, no algo que el cliente declare)."""
    return clave_cliente(request.client.host if request.client else "?")


def _alcance(request: Request, clave: str) -> tuple:
    """Las claves no se comparten entre clientes: A no puede obtener el trabajo de B adivinando su clave. Se guarda
    el sha256 de la clave, no la clave."""
    return _cliente(request), hashlib.sha256(clave.encode("ascii")).hexdigest()


def _booleano(nombre: str, valor: str) -> bool:
    v = str(valor).strip().lower()
    if v in ("1", "true", "si", "sí", "yes"):
        return True
    if v in ("0", "false", "no", ""):
        return False
    raise Rechazo(400, "parametro_invalido", f"{nombre} debe ser 1/0 o true/false")


def leer_parametros(tipo: str, crudos: dict) -> dict:
    """Valida los parámetros contra una lista cerrada: un error tipográfico no pasa en silencio.

    Acepta los nombres en español y en inglés (``pages``, ``tables``, ``mode``...); si un mismo parámetro llega
    con los dos, 400. Todo lo demás (límites, rangos, tipos) es el mismo código para los dos idiomas.
    """
    tipo = tipo_servicio_es(tipo)
    try:
        crudos = unir_nombres(crudos, HTTP_PARAMETROS)
    except ValueError as exc:
        raise _duplicado(exc) from None
    if "modo" in crudos:
        crudos["modo"] = modo_es(crudos["modo"])
    if isinstance(crudos.get("tipo_valor"), str) and crudos["tipo_valor"] in VALORES_TIPO_VALOR:
        crudos["tipo_valor"] = VALORES_TIPO_VALOR[crudos["tipo_valor"]]
    if tipo not in TIPOS:
        raise Rechazo(400, "tipo_invalido", f"tipo debe ser uno de {', '.join(TIPOS)}")
    desconocidos = sorted(set(crudos) - _PARAMETROS)
    if desconocidos:
        raise Rechazo(400, "parametro_desconocido", f"parámetros no admitidos: {', '.join(desconocidos)[:200]}")
    params: dict = {}
    if crudos.get("paginas"):
        if tipo in BINARIOS:
            raise Rechazo(400, "parametro_invalido", f"paginas no se admite con tipo={tipo}")
        m = re.fullmatch(r"(\d{1,5})(?:-(\d{1,5}))?", str(crudos["paginas"]).strip())
        if not m:
            raise Rechazo(400, "parametro_invalido", "paginas debe ser N o N-M (desde 1)")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if a < 1 or b < a:
            raise Rechazo(400, "parametro_invalido", "paginas debe ser N o N-M con 1 <= N <= M")
        params["paginas"] = (a, b)
    if "tablas" in crudos:
        params["tablas"] = _booleano("tablas", crudos["tablas"])
    for nombre in ("sin_marginales", "sin_figuras"):
        if nombre in crudos:
            if tipo != "markdown":
                raise Rechazo(400, "parametro_invalido", f"{nombre} solo vale con tipo=markdown")
            params[nombre] = _booleano(nombre, crudos[nombre])
    if "modo" in crudos or "transcrito" in crudos:
        if tipo != "pdf":
            raise Rechazo(400, "parametro_invalido", "modo y transcrito solo valen con tipo=pdf")
        if "modo" in crudos:
            if crudos["modo"] not in MODOS_PDF:
                raise Rechazo(400, "parametro_invalido", f"modo debe ser uno de {', '.join(MODOS_PDF)}")
            params["modo"] = crudos["modo"]
        if "transcrito" in crudos:
            params["transcrito"] = _booleano("transcrito", crudos["transcrito"])
    if tipo == "ubicar":
        valor = str(crudos.get("valor") or "")
        if not valor.strip() or len(valor) > 1000:
            raise Rechazo(400, "parametro_invalido", "ubicar exige valor (1 a 1000 caracteres)")
        params["valor"] = valor
        if crudos.get("tipo_valor"):
            if str(crudos["tipo_valor"]) not in TIPOS_VALOR:
                raise Rechazo(400, "parametro_invalido", f"tipo_valor debe ser uno de {', '.join(TIPOS_VALOR)}")
            params["tipo_valor"] = str(crudos["tipo_valor"])
        if "umbral" in crudos:
            try:
                umbral = float(crudos["umbral"])
            except (TypeError, ValueError):
                umbral = -1.0
            if not 0.0 < umbral <= 1.0:
                raise Rechazo(400, "parametro_invalido", "umbral debe estar en (0, 1]")
            params["umbral"] = umbral
    elif "valor" in crudos or "tipo_valor" in crudos or "umbral" in crudos:
        raise Rechazo(400, "parametro_invalido", "valor/tipo_valor/umbral solo valen con tipo=ubicar")
    return params


def _nombre_seguro(nombre) -> str | None:
    """Etiqueta del cliente: solo se devuelve en JSON, jamás se usa como ruta."""
    if not nombre:
        return None
    limpio = "".join(c for c in str(nombre) if unicodedata.category(c)[0] != "C")
    return limpio[:200] or None


def _largo_declarado(request: Request, maximo: int) -> int | None:
    crudo = request.headers.get("content-length")
    if crudo is None:
        return None
    if not crudo.isdigit():
        raise Rechazo(400, "cuerpo_invalido", "Content-Length inválido")
    if int(crudo) > maximo:
        raise Rechazo(413, "cuerpo_demasiado_grande", f"el cuerpo supera {maximo // 2 ** 20} MiB")
    return int(crudo)


async def _recibir(request: Request, maximo: int, plazo: int, destino: Path | None = None,
                   huella=None) -> bytearray | int:
    """Cuerpo en streaming con tope de bytes y de tiempo (cliente lento = 408); ``huella``: hash que se alimenta."""
    total = 0
    partes = bytearray()

    async def leer(archivo):
        nonlocal total
        async for trozo in request.stream():
            total += len(trozo)
            if total > maximo:
                raise Rechazo(413, "cuerpo_demasiado_grande", f"el cuerpo supera {maximo // 2 ** 20} MiB")
            if huella is not None:
                huella.update(trozo)
            if archivo is not None:
                archivo.write(trozo)
            else:
                partes.extend(trozo)

    try:
        if destino is not None:
            with open(destino, "wb") as archivo:
                await asyncio.wait_for(leer(archivo), plazo)
            return total
        await asyncio.wait_for(leer(None), plazo)
        return partes   # bytearray: sin la copia de max_cuerpo que hacía bytes()
    except asyncio.TimeoutError:
        raise Rechazo(408, "subida_lenta", f"el cuerpo no llegó completo en {plazo} s") from None


def _tipo_contenido(request: Request) -> str:
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


async def _admitir_subida(request: Request, tipo: str, params: dict, sincrono: bool) -> tuple[Trabajo, bool]:
    """(trabajo, repetido): ``repetido`` si la Idempotency-Key ya tenía trabajo (no se encola otro)."""
    g: Gestor = request.app.state.gestor
    cfg: Configuracion = request.app.state.cfg
    ctipo = _tipo_contenido(request)
    # no se aceptan tipos de formulario: un navegador no puede mandar este POST sin preflight CORS
    if not (ctipo in ("application/octet-stream", "application/pdf") or ctipo.startswith("image/")):
        raise Rechazo(415, "tipo_no_admitido",
                      "Content-Type debe ser application/pdf, image/* o application/octet-stream")
    largo = _largo_declarado(request, cfg.max_cuerpo)
    nombre = _nombre_seguro(params.pop("nombre", None))
    clave = None if sincrono else _clave_idempotencia(request)
    huella = None
    if clave is not None:
        huella = hashlib.sha256(json.dumps([tipo, params, nombre], sort_keys=True, default=str).encode("utf-8"))
        huella.update(b"\0")
    with g.reservar(1, largo or cfg.max_cuerpo) as reserva:
        ident, carpeta = g.nueva_carpeta()
        admitido = False
        try:
            subida = carpeta / "subida"
            n = await _recibir(request, cfg.max_cuerpo, cfg.plazo_subida, subida, huella)
            if n == 0:
                raise Rechazo(400, "cuerpo_vacio", "el cuerpo está vacío")
            with open(subida, "rb") as f:
                ext = detectar_extension(f.read(1024))
            if ext is None:
                raise Rechazo(415, "formato_no_admitido", "el contenido no es PDF, PNG, JPEG, TIFF, BMP ni WEBP")
            entrada = carpeta / ("entrada" + ext)
            subida.rename(entrada)
            t = Trabajo(id=ident, tipo=tipo, params=params, dir=carpeta, entrada=entrada, bytes=n,
                        max_paginas=cfg.sinc_paginas if sincrono else None, sincrono=sincrono, nombre=nombre,
                        cliente=_cliente(request))
            idem = None if clave is None else (_alcance(request, clave), huella.hexdigest())
            elegido = reserva.confirmar([t], idem)[0]
            admitido = elegido is t   # repetido: se descarta la carpeta recién subida y se devuelve el de entonces
            return elegido, not admitido
        finally:
            if not admitido:
                g.descartar_carpeta(carpeta)


def _enlaces(t: Trabajo, en: bool = False) -> dict:
    if en:
        return {"estado": f"/v1/jobs/{t.id}", "resultado": f"/v1/jobs/{t.id}/result"}
    return {"estado": f"/v1/trabajos/{t.id}", "resultado": f"/v1/trabajos/{t.id}/resultado"}


def _vista(t: Trabajo, en: bool = False) -> dict:
    return {**t.vista(), "enlaces": _enlaces(t, en)}


def _respuesta_error_trabajo(t: Trabajo, en: bool = False) -> JSONResponse:
    e = t.error or {"codigo": "interno", "mensaje": "error interno", "http": 500}
    return _error(int(e.get("http", 500)), e.get("codigo", "interno"), e.get("mensaje", ""), en=en)


def _json_en_ingles(contenido: bytes) -> bytes:
    """Mismo JSON de resultado con las claves del glosario en inglés (mismo formato compacto del trabajador)."""
    return json.dumps(traducir_claves(json.loads(contenido), "en"), ensure_ascii=False).encode("utf-8")


def _es_json(mime) -> bool:
    return str(mime or "").split(";")[0].strip().lower() == "application/json"


# El español se sirve en trozos; en inglés el resultado se lee entero y se re-arma en memoria (~6 veces su tamaño,
# con el GIL tomado): sin tope, 16 lecturas de un resultado de 10 MB sumaban 1.1 GB y /salud tardaba 7 s
TRADUCCIONES_SIMULTANEAS = 2


async def _archivo_en(t: Trabajo, estado) -> Response:
    """Resultado JSON con las claves en inglés (opt-in): se lee entero y se traduce fuera del bucle de eventos."""
    if getattr(estado, "traducciones_en_curso", 0) >= TRADUCCIONES_SIMULTANEAS:
        raise ColaLlena()
    estado.traducciones_en_curso = getattr(estado, "traducciones_en_curso", 0) + 1
    try:
        ruta = t.dir / t.resultado["archivo"]
        try:
            crudo = await anyio.to_thread.run_sync(ruta.read_bytes)
        except OSError:
            raise Rechazo(410, "resultado_no_disponible", "el resultado ya no está disponible") from None
        cuerpo = await anyio.to_thread.run_sync(_json_en_ingles, crudo)
        del crudo
    finally:
        estado.traducciones_en_curso -= 1
    return Response(cuerpo, media_type=t.resultado.get("mime"),
                    headers={"content-length": str(len(cuerpo)), "x-legere-trabajo": t.id})


def _archivo(t: Trabajo, adjunto: bool) -> Response:
    """Abre el archivo ANTES de responder: si el conserje lo borra a la vez, el descriptor sigue
    sirviendo (POSIX) o el borrado falla y se reintenta (Windows)."""
    ruta = t.dir / t.resultado["archivo"]
    try:
        f = open(ruta, "rb")
    except OSError:
        raise Rechazo(410, "resultado_no_disponible", "el resultado ya no está disponible") from None
    tam = ruta.stat().st_size

    def trozos():
        try:
            while bloque := f.read(TROZO):
                yield bloque
        finally:
            f.close()
    cabeceras = {"content-length": str(tam), "x-legere-trabajo": t.id}
    if adjunto:
        cabeceras["content-disposition"] = f'attachment; filename="{t.resultado["archivo"]}"'
    return StreamingResponse(trozos(), media_type=t.resultado.get("mime", "application/octet-stream"),
                             headers=cabeceras)


# ----------------------------------------------------------------- rutas

@_manejar
async def crear_trabajo(request: Request) -> Response:
    en = request.state.en
    try:
        crudos = unir_nombres(dict(request.query_params), HTTP_PARAMETROS)
    except ValueError as exc:
        raise _duplicado(exc) from None
    tipo = tipo_servicio_es(crudos.pop("tipo", ""))
    params = leer_parametros(tipo, {**crudos})
    if "nombre" in crudos:
        params["nombre"] = crudos["nombre"]
    t, repetido = await _admitir_subida(request, tipo, params, sincrono=False)
    return _json(_vista(t, en), en, status_code=202,
                 headers={"location": f"/v1/{'jobs' if en else 'trabajos'}/{t.id}",
                          **(REPETIDA if repetido else {})})


@_manejar
async def sincrono(request: Request) -> Response:
    g: Gestor = request.app.state.gestor
    en = request.state.en
    tipo = tipo_servicio_es(request.path_params.get("tipo") or request.path_params.get("kind"))
    params = leer_parametros(tipo, dict(request.query_params))
    t, _ = await _admitir_subida(request, tipo, params, sincrono=True)
    loop = asyncio.get_running_loop()
    listo = loop.create_future()

    def aviso():
        try:
            loop.call_soon_threadsafe(lambda: listo.done() or listo.set_result(None))
        except RuntimeError:   # el bucle ya cerró (apagado)
            pass
    g.al_terminar(t, aviso)
    try:
        while not listo.done():
            await asyncio.wait({listo}, timeout=0.5)
            if not listo.done() and await request.is_disconnected():
                g.cancelar(t.id)   # el cliente se fue: no se gasta CPU en nadie
                return Response(status_code=499)
        if t.estado != "terminado":
            return _respuesta_error_trabajo(t, en)
        ruta = t.dir / t.resultado["archivo"]
        contenido = await anyio.to_thread.run_sync(ruta.read_bytes)
        if en and _es_json(t.resultado.get("mime")):
            contenido = await anyio.to_thread.run_sync(_json_en_ingles, contenido)
        return Response(contenido, media_type=t.resultado.get("mime"),
                        headers={"x-legere-paginas": str(t.resultado.get("paginas", 0)),
                                 **({"x-legere-parcial": "1"} if t.resultado.get("parcial") else {})})
    finally:
        if t.estado in ("terminado", "fallido", "cancelado"):
            g.olvidar(t)
        else:
            g.al_terminar(t, lambda: g.olvidar(t))


@_manejar
async def estado_trabajo(request: Request) -> Response:
    t = request.app.state.gestor.obtener(request.path_params["id"])
    if t is None:
        raise Rechazo(404, "no_existe", "trabajo inexistente o caducado")
    return _json(_vista(t, request.state.en), request.state.en)


@_manejar
async def resultado_trabajo(request: Request) -> Response:
    t = request.app.state.gestor.obtener(request.path_params["id"])
    if t is None:
        raise Rechazo(404, "no_existe", "trabajo inexistente o caducado")
    if t.estado in ("en_cola", "en_curso"):
        return _error(409, "no_terminado", f"el trabajo está {t.estado}", {"Retry-After": "1"}, request.state.en)
    if t.estado != "terminado":
        return _respuesta_error_trabajo(t, request.state.en)
    if request.state.en and _es_json(t.resultado.get("mime")):
        return await _archivo_en(t, request.app.state)
    return _archivo(t, adjunto=t.tipo in BINARIOS)


@_manejar
async def borrar_trabajo(request: Request) -> Response:
    t = request.app.state.gestor.cancelar(request.path_params["id"])
    if t is None:
        raise Rechazo(404, "no_existe", "trabajo inexistente o caducado")
    return _json({"id": t.id, "estado": t.estado if t.estado != "en_curso" else "cancelando"}, request.state.en)


LOTES_SIMULTANEOS = 2   # cada lote vive entero en memoria (cuerpo + JSON + base64): ~4 veces max_cuerpo


def _json_lote(cuerpo) -> object:
    try:
        return json.loads(cuerpo)
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise Rechazo(400, "json_invalido", "el cuerpo no es JSON válido") from None


@_manejar
async def crear_lote(request: Request) -> Response:
    cfg: Configuracion = request.app.state.cfg
    if _tipo_contenido(request) != "application/json":
        raise Rechazo(415, "tipo_no_admitido", "un lote se manda como application/json")
    _largo_declarado(request, cfg.max_cuerpo)
    # sin este tope, N conexiones con lotes de max_cuerpo sumaban N x ~4 x max_cuerpo de RAM antes de la reserva
    estado = request.app.state
    if getattr(estado, "lotes_en_curso", 0) >= LOTES_SIMULTANEOS:
        raise ColaLlena()
    estado.lotes_en_curso = getattr(estado, "lotes_en_curso", 0) + 1
    try:
        return await _crear_lote(request, cfg)
    finally:
        estado.lotes_en_curso -= 1


async def _crear_lote(request: Request, cfg: Configuracion) -> Response:
    g: Gestor = request.app.state.gestor
    clave = _clave_idempotencia(request)
    huella = hashlib.sha256(b"lote\0") if clave is not None else None
    cuerpo = await _recibir(request, cfg.max_cuerpo, cfg.plazo_subida, huella=huella)
    datos = await anyio.to_thread.run_sync(_json_lote, cuerpo)   # decenas de MB: fuera del bucle de eventos
    n_cuerpo = len(cuerpo)
    del cuerpo
    en = request.state.en
    try:
        if isinstance(datos, dict):   # los campos del cuerpo valen en español y en inglés; los dos a la vez, 400
            datos = unir_nombres(datos, HTTP_LOTE, "campo")
    except ValueError as exc:
        raise _duplicado(exc) from None
    if not isinstance(datos, dict) or not isinstance(datos.get("documentos"), list):
        raise Rechazo(400, "lote_invalido", 'se espera {"tipo": ..., "documentos": [{"contenido": base64}]}')
    docs = datos["documentos"]
    if not docs:
        raise Rechazo(400, "lote_invalido", "el lote está vacío")
    if len(docs) > min(cfg.max_lote, g.capacidad()):
        raise Rechazo(413, "lote_demasiado_grande", f"un lote admite hasta {min(cfg.max_lote, g.capacidad())} documentos")
    tipo = tipo_servicio_es(str(datos.get("tipo", "")))
    crudos = datos.get("parametros") or {}
    if not isinstance(crudos, dict):
        raise Rechazo(400, "lote_invalido", "parametros debe ser un objeto")
    params = leer_parametros(tipo, {str(k): str(v) for k, v in crudos.items()})
    lote = __import__("secrets").token_hex(16)
    with g.reservar(len(docs), n_cuerpo) as reserva:
        trabajos, carpetas = [], []
        try:
            for i, d in enumerate(docs):
                try:
                    if isinstance(d, dict):
                        d = unir_nombres(d, HTTP_LOTE, "campo")
                except ValueError as exc:
                    raise _duplicado(exc) from None
                if not isinstance(d, dict) or not isinstance(d.get("contenido"), str):
                    raise Rechazo(400, "lote_invalido", f"documento {i}: falta contenido (base64)")
                try:
                    contenido = base64.b64decode(d["contenido"], validate=True)
                except (binascii.Error, ValueError):
                    raise Rechazo(400, "lote_invalido", f"documento {i}: base64 inválido") from None
                ext = detectar_extension(contenido[:1024]) if contenido else None
                if ext is None:
                    raise Rechazo(415, "formato_no_admitido", f"documento {i}: no es PDF, PNG, JPEG, TIFF, BMP ni WEBP")
                ident, carpeta = g.nueva_carpeta()
                carpetas.append(carpeta)
                entrada = carpeta / ("entrada" + ext)
                entrada.write_bytes(contenido)
                trabajos.append(Trabajo(id=ident, tipo=tipo, params=dict(params), dir=carpeta, entrada=entrada,
                                        bytes=len(contenido), lote=lote, nombre=_nombre_seguro(d.get("nombre")),
                                        cliente=_cliente(request)))
            idem = None if clave is None else (_alcance(request, clave), huella.hexdigest())
            elegidos = reserva.confirmar(trabajos, idem)
        except BaseException:
            for carpeta in carpetas:
                g.descartar_carpeta(carpeta)
            raise
    repetido = elegidos[0] is not trabajos[0]
    if repetido:   # el lote de entonces: lo recién subido no se encoló
        for carpeta in carpetas:
            g.descartar_carpeta(carpeta)
        lote, trabajos = elegidos[0].lote, elegidos
    return _json({"lote": lote, "trabajos": [_vista(t, en) for t in trabajos]}, en,
                 status_code=202, headers={"location": f"/v1/{'batches' if en else 'lotes'}/{lote}",
                                           **(REPETIDA if repetido else {})})


@_manejar
async def estado_lote(request: Request) -> Response:
    trabajos = request.app.state.gestor.lote(request.path_params["id"])
    if trabajos is None:
        raise Rechazo(404, "no_existe", "lote inexistente o caducado")
    por_estado: dict[str, int] = {}
    for t in trabajos:
        por_estado[t.estado] = por_estado.get(t.estado, 0) + 1
    activo = any(t.estado in ("en_cola", "en_curso") for t in trabajos)
    return _json({"lote": request.path_params["id"], "estado": "en_curso" if activo else "terminado",
                  "total": len(trabajos), "por_estado": por_estado,
                  "trabajos": [t.vista() for t in trabajos]}, request.state.en)


async def salud(request: Request) -> Response:
    g: Gestor = request.app.state.gestor
    r = g.resumen()
    en = _pide_en(request.headers)
    if not r["admite"]:
        return _json({"estado": "apagando"}, en, status_code=503)
    if not r["trabajadores_listos"]:
        return _json({"estado": "arrancando"}, en, status_code=503)
    return _json({"estado": "ok"}, en)


def _cuantil(valores: list[float], q: float) -> float:
    if not valores:
        return 0.0
    orden = sorted(valores)
    return orden[min(len(orden) - 1, int(q * len(orden)))]


async def metricas(request: Request) -> Response:
    g: Gestor = request.app.state.gestor
    r = g.resumen()
    m = g.metricas
    lineas = []
    for nombre in ("en_cola", "en_curso", "trabajadores_listos", "trabajadores", "capacidad", "guardados",
                   "bytes_en_uso"):
        lineas += [f"# TYPE legere_servicio_{nombre} gauge", f"legere_servicio_{nombre} {r[nombre]}"]
    lineas.append("# TYPE legere_servicio_eventos_total counter")
    for nombre, valor in sorted(dict(m.contadores).items()):
        lineas.append(f'legere_servicio_eventos_total{{evento="{nombre}"}} {valor}')
    lineas += ["# TYPE legere_servicio_paginas_total counter", f"legere_servicio_paginas_total {m.paginas}",
               "# TYPE legere_servicio_duracion_segundos summary"]
    durs = list(m.duraciones)
    for q in (0.5, 0.9, 0.99):
        lineas.append(f'legere_servicio_duracion_segundos{{quantile="{q}"}} {_cuantil(durs, q):.4f}')
    lineas.append(f"legere_servicio_duracion_segundos_count {len(durs)}")
    return PlainTextResponse("\n".join(lineas) + "\n", media_type="text/plain; version=0.0.4")


async def _http_error(request: Request, exc: HTTPException) -> Response:
    codigos = {404: "no_existe", 405: "metodo_no_admitido"}
    return _error(exc.status_code, codigos.get(exc.status_code, "error_http"), "ruta o método no admitido",
                  en=_pide_en(request.headers))


async def _interno(request: Request, exc: Exception) -> Response:
    _log.error("error interno en %s: %s", request.url.path, type(exc).__name__)
    return _error(500, "interno", "error interno", en=_pide_en(request.headers))


# ----------------------------------------------------------------- protección (ASGI)

def clave_cliente(ip: str) -> str:
    """Clave del limitador: la IPv4, o el prefijo /64 de una IPv6 (quien tiene una IPv6 controla su /64
    entero: contar por dirección dejaba pasar cualquier tasa rotando direcciones)."""
    try:
        direccion = ipaddress.ip_address(ip)
    except ValueError:
        return ip
    if direccion.version == 6:
        if direccion.ipv4_mapped is not None:
            return str(direccion.ipv4_mapped)
        # NAT64/SIIT con el prefijo bien conocido (RFC 6052): cada cliente IPv4 llega como 64:ff9b::a.b.c.d y
        # todos caerían en el mismo /64 (uno agotaría el cupo de todos); cuenta su IPv4, como la mapeada
        if direccion in _NAT64:
            return str(ipaddress.IPv4Address(int(direccion) & 0xFFFFFFFF))
        return str(ipaddress.IPv6Network((direccion, 64), strict=False))
    return ip


_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")
RUTAS_PUBLICAS = ("/salud", "/health")   # sin token ni límite de tasa: la misma ruta con sus dos nombres


class Proteccion:
    """Cabeceras seguras, Host permitido (anti DNS rebinding), framing sin ambigüedad, límite de tasa y token."""

    MAX_CUBETAS = 50_000

    def __init__(self, app, cfg: Configuracion):
        self.app, self.cfg = app, cfg
        self.hosts = cfg.hosts_permitidos()
        self._token = hashlib.sha256(cfg.token.encode("utf-8")).digest() if cfg.token else None
        self._cubetas: dict[str, list[float]] = {}   # orden = último uso (la más vieja primero)
        self._reloj = time.monotonic

    def _permitir(self, ip: str) -> bool:
        tasa = self.cfg.tasa
        if not tasa:
            return True
        ahora = self._reloj()
        cliente = clave_cliente(ip)
        fichas, antes = self._cubetas.pop(cliente, (float(tasa), ahora))
        # poda amortizada O(1): una cubeta quieta 60 s está llena (igual que no tenerla); con más clientes
        # activos que el tope se descarta la más vieja (ese cliente recupera su cupo: se degrada a permitir)
        for viejo, (_, uso) in list(itertools.islice(self._cubetas.items(), 2)):
            if ahora - uso >= 60 or len(self._cubetas) >= self.MAX_CUBETAS:
                del self._cubetas[viejo]
        fichas = min(float(tasa), fichas + (ahora - antes) * tasa / 60.0)
        if fichas < 1.0:
            self._cubetas[cliente] = [fichas, ahora]
            return False
        self._cubetas[cliente] = [fichas - 1.0, ahora]
        return True

    def _autorizado(self, cabeceras: Headers) -> bool:
        if self._token is None:
            return True
        esquema, _, valor = cabeceras.get("authorization", "").partition(" ")
        if esquema.lower() != "bearer":
            return False
        # digest de ambos lados: tiempo constante también respecto al largo
        return hmac.compare_digest(hashlib.sha256(valor.strip().encode("utf-8")).digest(), self._token)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def enviar(mensaje):
            if mensaje["type"] == "http.response.start":
                h = MutableHeaders(scope=mensaje)
                for clave, valor in CABECERAS:
                    h[clave] = valor
            await send(mensaje)

        cabeceras = Headers(scope=scope)
        en = _pide_en(cabeceras)
        if self.hosts is not None and cabeceras.get("host", "").lower() not in self.hosts:
            return await _error(421, "host_no_permitido", "cabecera Host no admitida", en=en)(scope, receive, enviar)
        if "transfer-encoding" in cabeceras and "content-length" in cabeceras:
            # h11 enmarca por chunked e ignora el largo; un proxy delante que use el largo vería otra petición
            # (request smuggling) y la reserva de disco se haría con un largo falso. RFC 9112 §6.1: rechazar y cerrar
            return await _error(400, "cuerpo_invalido", "Content-Length y Transfer-Encoding a la vez",
                                {"Connection": "close"}, en)(scope, receive, enviar)
        if scope["path"] not in RUTAS_PUBLICAS:
            cliente = (scope.get("client") or ("?",))[0]
            if not self._permitir(cliente):
                return await _error(429, "tasa_excedida", "demasiadas peticiones; reintente más tarde",
                                    {"Retry-After": "1"}, en)(scope, receive, enviar)
            if not self._autorizado(cabeceras):
                return await _error(401, "no_autorizado", "falta el token o no es válido",
                                    {"WWW-Authenticate": "Bearer"}, en)(scope, receive, enviar)
        return await self.app(scope, receive, enviar)


def crear_app(cfg: Configuracion | None = None, gestor: Gestor | None = None, esperar: float = 0.0):
    """App ASGI lista para uvicorn. El gestor arranca y se apaga con el ciclo de vida."""
    cfg = cfg or Configuracion.desde_entorno()
    gestor = gestor or Gestor(cfg)

    @asynccontextmanager
    async def ciclo(app):
        await anyio.to_thread.run_sync(gestor.iniciar, esperar)
        try:
            yield
        finally:
            await anyio.to_thread.run_sync(gestor.cerrar)

    # cada ruta tiene su nombre español y su nombre inglés (``_ingles.HTTP_RUTAS``), con el MISMO manejador
    rutas = []
    for es, en, manejador, metodos in (
            ("/salud", "/health", salud, ["GET"]),
            ("/metricas", "/metrics", metricas, ["GET"]),
            ("/v1/trabajos", "/v1/jobs", crear_trabajo, ["POST"]),
            ("/v1/trabajos/{id:str}", "/v1/jobs/{id:str}", estado_trabajo, ["GET"]),
            ("/v1/trabajos/{id:str}", "/v1/jobs/{id:str}", borrar_trabajo, ["DELETE"]),
            ("/v1/trabajos/{id:str}/resultado", "/v1/jobs/{id:str}/result", resultado_trabajo, ["GET"]),
            ("/v1/sincrono/{tipo:str}", "/v1/sync/{kind:str}", sincrono, ["POST"]),
            ("/v1/lotes", "/v1/batches", crear_lote, ["POST"]),
            ("/v1/lotes/{id:str}", "/v1/batches/{id:str}", estado_lote, ["GET"])):
        rutas += [Route(es, manejador, methods=metodos), Route(en, manejador, methods=metodos)]
    app = Starlette(routes=rutas, lifespan=ciclo,
                    exception_handlers={HTTPException: _http_error, Exception: _interno})
    app.state.gestor, app.state.cfg = gestor, cfg
    return Proteccion(app, cfg)


def opciones_uvicorn(cfg: Configuracion) -> dict:
    from legereocr.servicio.protocolo import protocolo_con_plazo   # importa uvicorn: solo al servir
    return {"host": cfg.host.strip("[]"), "port": cfg.puerto, "access_log": False, "server_header": False,
            "limit_concurrency": cfg.conexiones, "timeout_keep_alive": 5, "ws": "none",
            "http": protocolo_con_plazo(cfg.plazo_cabeceras),
            "lifespan": "on", "log_level": "warning", "h11_max_incomplete_event_size": 16 * 1024,
            "timeout_graceful_shutdown": cfg.apagado + 10}


def servir(cfg: Configuracion | None = None, **pisar) -> None:
    """Arranca el servicio (bloquea hasta Ctrl+C / SIGTERM, con apagado ordenado)."""
    import uvicorn

    cfg = cfg or Configuracion.desde_entorno(**pisar)
    for aviso in avisos_despliegue(cfg):
        _log.warning("%s", aviso)
    uvicorn.run(crear_app(cfg), **opciones_uvicorn(cfg))
