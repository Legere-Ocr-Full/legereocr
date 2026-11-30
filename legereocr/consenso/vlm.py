"""Consenso rec + VLM por tipo de campo (opt-in; auditoría 2026-10, estado-del-arte §6.2).

Un VLM de documento (PaddleOCR-VL-1.6 servido por ``servicios/vlm``) vuelve a leer SOLO los renglones que
contienen campos críticos (cifras/montos, fechas, códigos), nunca la página. El reconocedor y el VLM fallan en
casos distintos y los errores del reconocedor son confiados, así que la señal útil es la DISCREPANCIA, no la
confianza.

Política:

* Una discrepancia entre los campos críticos del reconocedor y los del VLM NO quita texto ni reordena nada: el renglón
  queda donde estaba (no pasa a dudoso) y la lectura alternativa se publica en ``diagnostico["consenso_vlm"]
  ["discrepancias"]`` (índice y orden del renglón, caja, lectura del reconocedor, del VLM y campos de cada uno), que
  viaja en el JSON. Quien consume la salida decide.
* El texto se reemplaza SOLO si la lectura del reconocedor viola la restricción de forma (fecha imposible, monto con
  grupos mal formados) y la del VLM la cumple.
* La comparación es tolerante a artefactos (mayúsculas, puntuación, separadores de miles, espacios, cifras partidas o
  unidas por la segmentación del recorte): solo cuenta como discrepancia lo que cambia los caracteres alfanuméricos.
* Presupuesto por página (``max_recortes``, ``LEGERE_VLM_MAX``; 8 por defecto): se consultan primero los renglones de
  los campos de la capa relacional y los montos, luego fechas, cifras y códigos.
* Servicio caído, tiempo agotado o respuesta inválida: un aviso y se sigue sin consenso (la página no cambia).

Sin URL (parámetro o ``LEGERE_VLM``) no se importa nada pesado y no hay red: ``aplicar_consenso`` devuelve la página
tal cual. Solo se aceptan servicios en localhost salvo ``permitir_remoto=True`` (las imágenes saldrían de la máquina).
Red: nunca se siguen redirecciones (el cuerpo con los recortes iría a otro destino y la respuesta de un tercero pasaría
por la del VLM); a un servicio local se va SIN proxy (un proxy del sistema sacaría los recortes de la máquina); con
``permitir_remoto`` se avisa una vez por host de que los datos salen sin autenticación del cliente.
"""

from __future__ import annotations

import base64
import dataclasses
import functools
import http.client
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

MAX_RECORTES = 8                  # renglones por página (presupuesto; LEGERE_VLM_MAX o max_recortes=)
MAX_PIXELES_RECORTE = 1_500_000   # recorte más grande: se omite
LADO_MINIMO = 8
MARGEN = 6
LADO_MAXIMO = 1600                # un recorte más largo se reduce
MAX_BYTES_PNG = 4_000_000
MAX_BYTES_RESPUESTA = 262_144
MAX_CARACTERES_VLM = 2_000
TIMEOUT_S = 120.0
PROMPT = "OCR:"

FECHA = re.compile(r"(?<!\d)(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?!\d)|(?<!\d)(\d{4})([/.-])(\d{1,2})\6(\d{1,2})(?!\d)")
FECHA_ROTA = re.compile(r"(?<![\w])\d{1,2}[/.-][0-9A-Za-z]{1,2}[/.-][0-9A-Za-z]{4}(?!\w)")   # fecha con letras: forma inválida
MONTO = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+[.,]\d{2})(?!\w)")
CIFRAS = re.compile(r"(?<![\w.,])\d{4,}(?!\w)")
CODIGO = re.compile(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[^\W\d_])[\w-]{5,}(?![\w-])")
CONFUNDIBLE = re.compile(r"[OIlSB]")
MONTO_BIEN = re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d{1,3}(?:\.\d{3})*(?:,\d{1,2})?|\d+")


_log = logging.getLogger("legereocr.consenso.vlm")
_avisados_remotos: set[str] = set()


class ErrorVLM(Exception):
    """Fallo del servicio VLM (red, tiempo, respuesta inválida)."""


class _SinRedirecciones(urllib.request.HTTPRedirectHandler):
    """No sigue NINGUNA redirección (``urllib`` las sigue por defecto, también a otro host)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise ErrorVLM(f"el VLM respondió con una redirección (HTTP {code}): no se siguen")

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302   # 3.10 no enruta el 308 (3.11+ sí)


class _Plazo:
    """Plazo TOTAL de una petición: al vencer, corta sus sockets.

    El ``timeout`` de urllib es por operación de socket: un servicio que manda un
    byte cada 119 s retendría la página sin límite. Un temporizador hace
    ``shutdown`` de los sockets de la conexión y la lectura bloqueada termina.
    """

    def __init__(self, segundos: float):
        self.segundos = segundos
        self.vencido = False
        self._sockets: list = []
        self._candado = threading.Lock()
        self._temporizador = threading.Timer(segundos, self._vencer)
        self._temporizador.daemon = True

    def __enter__(self):
        self._temporizador.start()
        return self

    def __exit__(self, *exc):
        self._temporizador.cancel()
        return False

    def vigilar(self, sock) -> None:
        with self._candado:
            self._sockets.append(sock)
            vencido = self.vencido
        if vencido:                          # venció mientras se conectaba
            _cortar(sock)

    def _vencer(self) -> None:
        with self._candado:
            self.vencido = True
            sockets = list(self._sockets)
        for sock in sockets:
            _cortar(sock)


def _cortar(sock) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:                          # ya cerrado, o envuelto por TLS (detach)
        pass


class _ConPlazo:
    """Conexión que entrega al ``_Plazo`` su socket crudo (antes del TLS) y el final."""

    def __init__(self, *args, plazo: _Plazo, **kwargs):
        super().__init__(*args, **kwargs)
        self._plazo = plazo
        crear = self._create_connection

        def _crear(*a, **k):
            sock = crear(*a, **k)
            plazo.vigilar(sock)
            return sock
        self._create_connection = _crear

    def connect(self):
        super().connect()
        self._plazo.vigilar(self.sock)


class _HTTPConPlazo(_ConPlazo, http.client.HTTPConnection):
    pass


class _HTTPSConPlazo(_ConPlazo, http.client.HTTPSConnection):
    pass


class _ManejadorHTTP(urllib.request.HTTPHandler):
    def __init__(self, plazo: _Plazo):
        super().__init__()
        self._plazo = plazo

    def http_open(self, req):
        return self.do_open(functools.partial(_HTTPConPlazo, plazo=self._plazo), req)


class _ManejadorHTTPS(urllib.request.HTTPSHandler):
    def __init__(self, plazo: _Plazo):
        super().__init__()
        self._plazo = plazo

    def https_open(self, req):
        return self.do_open(functools.partial(_HTTPSConPlazo, plazo=self._plazo), req,
                            context=self._context)


def _sin_credenciales(url: str) -> str:
    """``url`` sin el ``usuario:clave@`` (va a avisos y al JSON de salida)."""
    return re.sub(r"^([A-Za-z][A-Za-z0-9+.-]*://)?.*@", r"\1***@", str(url).strip(), flags=re.DOTALL)


def _abridor(local: bool, plazo: _Plazo | None = None) -> urllib.request.OpenerDirector:
    manejadores: list = [_SinRedirecciones()]
    if plazo is not None:
        manejadores += [_ManejadorHTTP(plazo), _ManejadorHTTPS(plazo)]
    if local:
        manejadores.append(urllib.request.ProxyHandler({}))   # loopback: jamás por un proxy
    return urllib.request.build_opener(*manejadores)


def url_vlm(vlm: str | bool | None = None) -> str | None:
    """URL efectiva: el parámetro si es texto, si no ``LEGERE_VLM``. ``None``/``False``/``""``/``"0"`` = apagado."""
    if vlm is False:
        return None
    valor = vlm if isinstance(vlm, str) else os.environ.get("LEGERE_VLM", "")
    valor = (valor or "").strip()
    return None if valor in ("", "0") else valor


def _es_local(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ClienteVLM:
    """Cliente mínimo del endpoint ``/v1/chat/completions`` (llama.cpp server). Solo biblioteca estándar."""

    def __init__(self, url: str, *, timeout: float = TIMEOUT_S, permitir_remoto: bool = False,
                 prompt: str = PROMPT):
        u = urllib.parse.urlparse(url if "://" in url else "http://" + url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError(f"URL del VLM no válida: {_sin_credenciales(url)!r}")
        if u.username is not None or u.password is not None:
            raise ValueError("la URL del VLM no admite credenciales (usuario:clave@): "
                             f"{_sin_credenciales(url)!r}")
        local = _es_local(u.hostname)
        if not permitir_remoto and not local:
            raise ValueError("el VLM debe estar en localhost (permitir_remoto=True para otro host: "
                             "las imágenes saldrían de esta máquina)")
        if not local and u.hostname not in _avisados_remotos:
            _avisados_remotos.add(u.hostname)
            _log.warning("VLM remoto %s: los recortes de renglones (datos del documento) salen de esta "
                         "máquina hacia ese host%s y el cliente no se autentica; no se siguen redirecciones",
                         u.hostname, " SIN cifrar (http)" if u.scheme == "http" else "")
        self._local = local
        base = u.geturl().rstrip("/")
        self.endpoint = base if base.endswith("/chat/completions") else base + "/v1/chat/completions"
        self.timeout = float(timeout)
        self.prompt = prompt

    def leer(self, png: bytes) -> str:
        cuerpo = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            {"type": "text", "text": self.prompt}]}],
            "max_tokens": 160, "temperature": 0}
        req = urllib.request.Request(self.endpoint, json.dumps(cuerpo).encode(),
                                     {"Content-Type": "application/json"})
        plazo = _Plazo(self.timeout)
        try:
            # Esquema restringido a http/https en __init__; sin redirecciones (``_abridor``).
            with plazo, _abridor(self._local, plazo).open(req, timeout=self.timeout) as r:
                crudo = r.read(MAX_BYTES_RESPUESTA + 1)
            if plazo.vencido:                # el corte deja una lectura parcial, no un error
                raise ErrorVLM(f"el VLM superó el plazo total de {self.timeout:g} s")
            if len(crudo) > MAX_BYTES_RESPUESTA:
                raise ErrorVLM("respuesta del VLM demasiado grande")
            texto = json.loads(crudo)["choices"][0]["message"]["content"]
        except ErrorVLM:
            raise
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError):
                e.close()                    # su respuesta viviría en __cause__ con el socket abierto
            if plazo.vencido:
                raise ErrorVLM(f"el VLM superó el plazo total de {self.timeout:g} s") from e
            raise ErrorVLM(f"VLM inaccesible ({type(e).__name__})") from e
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise ErrorVLM("respuesta del VLM inválida") from e
        if not isinstance(texto, str):
            raise ErrorVLM("respuesta del VLM inválida")
        return texto[:MAX_CARACTERES_VLM]


# --- campos críticos -----------------------------------------------------------------------------------------

def limpiar_vlm(texto: str) -> str:
    r"""Quita el envoltorio LaTeX con que el VLM adorna lo que lee (``\text{*****}``, ``$...$``)."""
    t = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", texto)
    t = re.sub(r"\\[,; !]", " ", t).replace("$", " ").replace("\\", " ")
    return re.sub(r"\s+", " ", t).strip()


def canonico(token: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", token).upper()


def _fecha_ok(m: re.Match) -> bool:
    from ..motores.formas import fecha_posible
    if m.group(1) is not None:
        return fecha_posible(int(m.group(1)), int(m.group(3)), int(m.group(4)))
    return fecha_posible(int(m.group(8)), int(m.group(7)), int(m.group(5)))


def campos_criticos(texto: str) -> list[tuple[str, str, bool]]:
    """``[(tipo, token, forma_valida)]`` de fechas, montos/cifras y códigos del texto (agnóstico de dominio)."""
    out: list[tuple[str, str, bool]] = []
    ocupado = bytearray(len(texto))                    # máscara de lo ya reclamado: consulta lineal, no O(n²)

    def libre(m):
        return not any(ocupado[m.start():m.end()])

    for m in FECHA.finditer(texto):
        out.append(("fecha", m.group(), _fecha_ok(m)))
        ocupado[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    for m in FECHA_ROTA.finditer(texto):
        if libre(m) and re.search(r"[A-Za-z]", m.group()):
            out.append(("fecha", m.group(), False))
            ocupado[m.start():m.end()] = b"\x01" * (m.end() - m.start())
    for tipo, rx in (("monto", MONTO), ("codigo", CODIGO), ("cifra", CIFRAS)):
        for m in rx.finditer(texto):
            if not libre(m):
                continue
            ocupado[m.start():m.end()] = b"\x01" * (m.end() - m.start())
            ok = bool(MONTO_BIEN.fullmatch(m.group())) if tipo == "monto" else True
            out.append((tipo, m.group(), ok))
    return out


def tope_recortes(max_recortes: int | None = None) -> int:
    """Presupuesto de recortes por página: parámetro, si no ``LEGERE_VLM_MAX``, si no ``MAX_RECORTES``."""
    if max_recortes is None:
        try:
            max_recortes = int(os.environ.get("LEGERE_VLM_MAX", ""))
        except ValueError:
            max_recortes = MAX_RECORTES
    return max(0, int(max_recortes))


_PESO_TIPO = {"monto": 3, "fecha": 2, "cifra": 1, "codigo": 1}


def prioridad(linea, campos, cajas_valor=()) -> float:
    """Más alto = se consulta antes. Valor de un campo relacional > monto > fecha > cifra/código."""
    p = max((_PESO_TIPO.get(t, 0) for t, _, _ in campos), default=0)
    x0, y0, x1, y1 = linea.caja
    for cx0, cy0, cx1, cy1 in cajas_valor:
        if x0 < cx1 and cx0 < x1 and y0 < cy1 and cy0 < y1:
            p += 10
            break
    if any(not ok for _, _, ok in campos):
        p += 5                       # forma inválida: candidato a corrección
    if any(t in ("codigo", "cifra") and CONFUNDIBLE.search(v) and re.search(r"\d", v) and len(v) >= 10
           for t, v, _ in campos):
        p += 1.5                     # id largo con dígitos y letras O/I/l: donde más confunde el reconocedor
    return p


def coinciden(campos_rec, campos_vlm, texto_rec: str = "", texto_vlm: str = "") -> bool:
    """True si ambas lecturas dicen lo mismo en sus campos críticos, salvo artefactos de comparación.

    Cada campo crítico de un lado debe aparecer, canónico (solo alfanuméricos, mayúsculas), dentro del texto completo
    del otro lado: así no cuentan las mayúsculas, la puntuación, los separadores de miles, los espacios, el orden ni
    que el recorte parta o una cifra de otra forma. Un dígito distinto sí es discrepancia.
    """
    cr, cv = canonico(texto_rec), canonico(texto_vlm)
    fr = [canonico(t) for _, t, _ in campos_rec]
    fv = [canonico(t) for _, t, _ in campos_vlm]
    return all(f in cv for f in fr) and all(f in cr for f in fv)


@dataclass
class Discrepancia:
    indice: int            # posición del renglón en ``pagina.lineas``
    rec: str               # texto del reconocedor
    vlm: str               # texto del VLM ya limpiado
    campos_rec: list[str]
    campos_vlm: list[str]
    reemplazado: bool = False
    orden: int = -1        # ``Linea.orden`` del renglón
    caja: tuple = ()       # caja del renglón en la imagen corregida


@dataclass
class InformeConsenso:
    activo: bool = False
    n_recortes: int = 0
    n_discrepancias: int = 0
    n_reemplazos: int = 0
    segundos: float = 0.0
    avisos: list[str] = field(default_factory=list)
    discrepancias: list[Discrepancia] = field(default_factory=list)


def _recortar(imagen, caja):
    """PNG del renglón con margen, o ``None`` si es inválido/hostil (tamaño)."""
    import cv2
    alto, ancho = imagen.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in caja)
    if not all(v == v and abs(v) < 1e7 for v in (x0, y0, x1, y1)):
        return None
    if x1 - x0 < LADO_MINIMO or y1 - y0 < LADO_MINIMO:
        return None
    x0, y0 = max(0, int(x0) - MARGEN), max(0, int(y0) - MARGEN)
    x1, y1 = min(ancho, int(x1) + MARGEN), min(alto, int(y1) + MARGEN)
    w, h = x1 - x0, y1 - y0
    if w < LADO_MINIMO or h < LADO_MINIMO or w * h > MAX_PIXELES_RECORTE:
        return None
    rec = imagen[y0:y1, x0:x1]
    if max(w, h) > LADO_MAXIMO:
        e = LADO_MAXIMO / max(w, h)
        rec = cv2.resize(rec, (max(1, int(w * e)), max(1, int(h * e))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", rec)
    if not ok or len(buf) > MAX_BYTES_PNG:
        return None
    return buf.tobytes()


def _sustituir(texto: str, campos_rec, campos_vlm) -> str | None:
    """Cambia los campos de forma inválida del rec por los de forma válida del VLM, 1 a 1 y del mismo tipo."""
    malos = [c for c in campos_rec if not c[2]]
    vistos = {canonico(r[1]) for r in campos_rec}
    buenos = [c for c in campos_vlm if c[2] and canonico(c[1]) not in vistos]
    if not malos or len(malos) != len(buenos):
        return None
    for (tm, vm, _), (tb, vb, _) in zip(malos, buenos):
        if tm != tb:
            return None
        texto = texto.replace(vm, vb, 1)
    return texto


def aplicar_consenso(pagina, imagen, vlm: str | bool | ClienteVLM | None = None, *, reemplazar: bool = True,
                     max_recortes: int | None = None, timeout: float = TIMEOUT_S,
                     permitir_remoto: bool = False):
    """Consenso rec + VLM sobre una página. Devuelve ``(pagina, InformeConsenso)``.

    ``imagen`` es la imagen CORREGIDA (BGR) en cuyas coordenadas está ``pagina``. Con ``vlm`` apagado devuelve la
    página sin tocar (sin imports pesados, sin red). Nunca lanza por el servicio: lo reporta en ``informe.avisos``.
    """
    informe = InformeConsenso()
    if isinstance(vlm, ClienteVLM):
        cliente = vlm
    else:
        url = url_vlm(vlm)
        if url is None:
            return pagina, informe
        try:
            cliente = ClienteVLM(url, timeout=timeout, permitir_remoto=permitir_remoto)
        except ValueError as e:
            informe.avisos.append(str(e))
            return pagina, informe
    informe.activo = True
    tope = tope_recortes(max_recortes)
    n_dud_antes = int(pagina.diagnostico.get("n_dudosas", 0) or 0)
    primera_dudosa = len(pagina.lineas) - n_dud_antes
    cajas_valor = [c.caja_valor for c in getattr(pagina, "campos", None) or []]
    t0 = time.perf_counter()
    nuevas = list(pagina.lineas)
    cand = []
    for i, ln in enumerate(pagina.lineas[:primera_dudosa]):   # las ya dudosas no gastan VLM
        campos_rec = campos_criticos(ln.texto or "")
        if campos_rec:
            cand.append((-prioridad(ln, campos_rec, cajas_valor), i, campos_rec))
    cand.sort(key=lambda c: (c[0], c[1]))
    if len(cand) > tope:
        informe.avisos.append(f"presupuesto de {tope} recortes por página: {len(cand) - tope} renglones sin consenso")
        cand = cand[:tope]
    for _, i, campos_rec in cand:
        ln = pagina.lineas[i]
        try:
            png = _recortar(imagen, ln.caja)
        except Exception as e:  # noqa: BLE001 - recorte hostil: se omite
            informe.avisos.append(f"recorte omitido ({type(e).__name__})")
            continue
        if png is None:
            continue
        informe.n_recortes += 1
        try:
            crudo = cliente.leer(png)
        except ErrorVLM as e:
            informe.avisos.append(f"{e}: se sigue sin consenso")
            break
        limpio = limpiar_vlm(crudo)
        if not limpio:
            continue
        campos_vlm = campos_criticos(limpio)
        if coinciden(campos_rec, campos_vlm, ln.texto or "", limpio):
            continue
        d = Discrepancia(i, ln.texto, limpio, [c[1] for c in campos_rec], [c[1] for c in campos_vlm],
                         orden=ln.orden, caja=tuple(float(v) for v in ln.caja))
        nuevo = _sustituir(ln.texto, campos_rec, campos_vlm) if reemplazar else None
        if nuevo is not None:
            palabras = ln.palabras if len(nuevo) == len(ln.texto) else []
            nuevas[i] = dataclasses.replace(ln, texto=nuevo, palabras=palabras)
            d.reemplazado = True
            informe.n_reemplazos += 1
        informe.discrepancias.append(d)
        informe.n_discrepancias += 1
    informe.segundos = time.perf_counter() - t0
    diag = {**pagina.diagnostico, "consenso_vlm": _resumen(informe)}
    return dataclasses.replace(pagina, lineas=nuevas, diagnostico=diag), informe


def _resumen(inf: InformeConsenso) -> dict:
    return {"n_recortes": inf.n_recortes, "n_discrepancias": inf.n_discrepancias, "n_reemplazos": inf.n_reemplazos,
            "segundos": round(inf.segundos, 2), "avisos": list(inf.avisos),
            "discrepancias": [{"indice": d.indice, "orden": d.orden, "caja": list(d.caja), "rec": d.rec,
                               "vlm": d.vlm, "campos_rec": d.campos_rec, "campos_vlm": d.campos_vlm,
                               "reemplazado": d.reemplazado} for d in inf.discrepancias]}
