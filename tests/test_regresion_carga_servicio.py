"""Carga: servicio HTTP y MCP con carga mixta real, con freno de sockets.

Freno de sockets (en una máquina compartida, agotar los puertos dinámicos tumba los demás servicios): UN
cliente keep-alive por hilo, como máximo 300 conexiones nuevas en toda la carga y la carga no arranca con 4000 o más
sockets en TIME_WAIT.
"""
import ctypes
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

MAX_CONEXIONES = 300
MAX_TIME_WAIT = 4000
NUMEROS = [str(513000 + 11 * i) for i in range(20)]   # seis cifras, ninguno contiene a otro


# ----------------------------------------------------------------- freno de sockets

def time_wait() -> int | None:
    """Sockets TCP en TIME_WAIT del equipo (None si no se puede medir)."""
    if sys.platform != "win32":
        return None
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-NetTCPConnection -State TimeWait -ErrorAction SilentlyContinue | Measure-Object).Count"],
                       capture_output=True, text=True, timeout=120)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return None


def esperar_time_wait(plazo: float = 180.0) -> int | None:
    limite = time.monotonic() + plazo
    while True:
        n = time_wait()
        if n is None or n < MAX_TIME_WAIT:
            return n
        if time.monotonic() > limite:
            pytest.skip(f"{n} sockets en TIME_WAIT (>= {MAX_TIME_WAIT}): la carga no arranca")
        time.sleep(10)


class Contador:
    def __init__(self, maximo: int = MAX_CONEXIONES):
        self.n, self.maximo, self._lock = 0, maximo, threading.Lock()

    def sumar(self) -> None:
        with self._lock:
            if self.n >= self.maximo:
                raise RuntimeError(f"freno de sockets: más de {self.maximo} conexiones nuevas")
            self.n += 1


class _Conexion(http.client.HTTPConnection):
    def __init__(self, *a, contador: Contador, **k):
        super().__init__(*a, **k)
        self._contador = contador

    def connect(self):
        self._contador.sumar()
        super().connect()


class ClienteKeepAlive:
    """Una conexión persistente; solo reconecta si el servidor la cerró (cada conexión nueva cuenta)."""

    def __init__(self, puerto: int, contador: Contador, timeout: float = 300):
        self.puerto = puerto
        self.c = _Conexion("127.0.0.1", puerto, timeout=timeout, contador=contador)

    def pedir(self, metodo, ruta, cuerpo=None, cabeceras=None):
        h = {"Host": f"127.0.0.1:{self.puerto}"}
        if cuerpo is not None:
            h["Content-Type"] = "application/octet-stream"
        h.update(cabeceras or {})
        for intento in range(2):
            reusada = self.c.sock is not None
            try:
                self.c.request(metodo, ruta, body=cuerpo, headers=h)
                r = self.c.getresponse()
                datos = r.read()
            except (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                self.c.close()
                if intento or not reusada:
                    raise
                continue   # el servidor cerró la conexión ociosa (keep-alive) justo antes: un reintento
            return r.status, {k.lower(): v for k, v in r.getheaders()}, datos
        raise AssertionError("inalcanzable")

    def cerrar(self):
        self.c.close()


# ----------------------------------------------------------------- documentos sintéticos

def _fuente(tam: int):
    from PIL import ImageFont
    for nombre in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            pass
    pytest.skip("sin fuente TrueType para las imágenes sintéticas")


def pagina(numero: str, ancho: int = 1100, alto: int = 420, tam: int = 48):
    from PIL import Image, ImageDraw
    im = Image.new("L", (ancho, alto), 255)
    d = ImageDraw.Draw(im)
    f = _fuente(tam)
    d.text((tam, alto // 6), "Solicitud de prueba", font=f, fill=0)
    d.text((tam, alto // 2), f"Codigo {numero}", font=f, fill=0)
    return im


def png(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def pdf(paginas) -> bytes:
    buf = io.BytesIO()
    rgb = [p.convert("RGB") for p in paginas]
    rgb[0].save(buf, "PDF", save_all=True, append_images=rgb[1:], resolution=150)
    return buf.getvalue()


def numeros_en(texto: str) -> set[str]:
    plano = "".join(texto.split())
    return {n for n in NUMEROS if n in plano}


# ----------------------------------------------------------------- procesos y memoria (Windows)

def memoria_privada_mb(pid: int) -> float | None:
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class _C(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage")]
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    h = k32.OpenProcess(0x1000 | 0x0010, False, pid)   # QUERY_LIMITED_INFORMATION | VM_READ
    if not h:
        return None
    try:
        c = _C()
        c.cb = ctypes.sizeof(c)
        return c.PrivateUsage / 2 ** 20 if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) else None
    finally:
        k32.CloseHandle(h)


def descendientes(pid: int) -> list[int]:
    """PIDs vivos que descienden de ``pid`` (Windows, por CIM)."""
    if sys.platform != "win32":
        return []
    consulta = subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" }"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    salida, _ = consulta.communicate(timeout=120)
    hijos: dict[int, list[int]] = {}
    for linea in salida.splitlines():
        partes = linea.split()
        if len(partes) == 2 and all(p.isdigit() for p in partes):
            hijos.setdefault(int(partes[1]), []).append(int(partes[0]))
    vistos, pila = [], list(hijos.get(pid, []))
    while pila:
        p = pila.pop()
        if p in vistos or p in (pid, consulta.pid):   # la consulta misma (y su conhost) no cuenta
            continue
        vistos.append(p)
        pila.extend(hijos.get(p, []))
    return sorted(vistos)


# ----------------------------------------------------------------- servicio HTTP real

class ServicioReal:
    """uvicorn en un hilo con un Gestor de procesos reales (modelos de verdad)."""

    def __init__(self, tmp: Path, **pisar):
        uvicorn = pytest.importorskip("uvicorn")
        from legereocr.servicio.app import crear_app, opciones_uvicorn
        from legereocr.servicio.cola import Gestor
        from legereocr.servicio.config import Configuracion

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind(("127.0.0.1", 0))
        self.cfg = Configuracion(puerto=self.socket.getsockname()[1], tmp=str(tmp), **pisar)
        self.cfg.validar()
        self.gestor = Gestor(self.cfg)
        self.server = uvicorn.Server(uvicorn.Config(crear_app(self.cfg, self.gestor, esperar=180),
                                                    **opciones_uvicorn(self.cfg)))
        self.hilo = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.hilo.start()
        limite = time.monotonic() + 240
        while not self.server.started and time.monotonic() < limite:
            time.sleep(0.1)
        assert self.server.started, "uvicorn no arrancó"

    def cerrar(self):
        self.server.should_exit = True
        self.hilo.join(120)
        self.socket.close()


FINALES = ("terminado", "fallido", "cancelado")


def _esperar_final(cli: ClienteKeepAlive, ident: str, plazo: float = 300.0) -> dict:
    limite = time.monotonic() + plazo
    while time.monotonic() < limite:
        st, _, cuerpo = cli.pedir("GET", f"/v1/trabajos/{ident}")
        if st == 404:
            return {"estado": "olvidado"}
        datos = json.loads(cuerpo)
        if datos.get("estado") in FINALES:
            return datos
        time.sleep(0.25)
    raise AssertionError(f"el trabajo {ident} no terminó en {plazo} s")


def _anotar(eventos: list, que: str, st: int, cuerpo: bytes, numero: str, esperar_numero: bool = False, **extra):
    texto = cuerpo.decode("utf-8", "replace")
    vistos = numeros_en(texto) if st == 200 else set()
    codigo = None
    if st >= 400 and cuerpo[:1] == b"{":
        codigo = json.loads(cuerpo).get("codigo")
    eventos.append({"que": que, "http": st, "propio": numero in vistos, "ajenos": sorted(vistos - {numero}),
                    "esperar_numero": esperar_numero, "codigo": codigo, **extra})


def cliente_mixto(i: int, puerto: int, contador: Contador, eventos: list) -> None:
    """Un cliente de la carga: su síncrono propio y, según ``i % 5``, grande, inválido, cancelado o con plazo."""
    numero = NUMEROS[i]
    cli = ClienteKeepAlive(puerto, contador)
    try:
        st, _, b = cli.pedir("POST", "/v1/sincrono/texto", png(pagina(numero)))
        _anotar(eventos, "sinc_texto", st, b, numero, esperar_numero=True)
        rol = i % 5
        if rol == 0:     # imagen grande, síncrona, a markdown
            st, _, b = cli.pedir("POST", "/v1/sincrono/markdown", png(pagina(numero, 3400, 4400, 140)))
            _anotar(eventos, "sinc_grande", st, b, numero)
        elif rol == 1:   # PDF de 6 páginas en asíncrono
            st, _, b = cli.pedir("POST", "/v1/trabajos?tipo=texto", pdf([pagina(numero)] * 6))
            ident = json.loads(b)["id"]
            fin = _esperar_final(cli, ident)
            st, _, b = cli.pedir("GET", f"/v1/trabajos/{ident}/resultado")
            _anotar(eventos, "asinc_pdf6", st, b, numero, esperar_numero=True, estado=fin.get("estado"))
            cli.pedir("DELETE", f"/v1/trabajos/{ident}")
        elif rol == 2:   # inválidos y demasiadas páginas en síncrono
            for que, cuerpo, ruta in (("png_basura", b"\x89PNG\r\n\x1a\n" + b"basura" * 300, "/v1/sincrono/texto"),
                                      ("sin_firma", bytes(range(256)) * 8, "/v1/sincrono/texto"),
                                      ("vacio", b"", "/v1/sincrono/texto"),
                                      ("pdf7_sinc", pdf([pagina(numero)] * 7), "/v1/sincrono/texto")):
                st, _, b = cli.pedir("POST", ruta, cuerpo)
                _anotar(eventos, que, st, b, numero)
        elif rol == 3:   # cancelado en cola o en curso
            st, _, b = cli.pedir("POST", "/v1/trabajos?tipo=ocr", pdf([pagina(numero)] * 6))
            ident = json.loads(b)["id"]
            time.sleep(0.3)
            st_del, _, _ = cli.pedir("DELETE", f"/v1/trabajos/{ident}")
            fin = _esperar_final(cli, ident)
            st, _, b = cli.pedir("GET", f"/v1/trabajos/{ident}/resultado")
            _anotar(eventos, "cancelado", st, b, numero, estado=fin.get("estado"), http_delete=st_del)
            cli.pedir("DELETE", f"/v1/trabajos/{ident}")
        else:            # 40 páginas en asíncrono: el plazo corta (resultado parcial o 504)
            st, _, b = cli.pedir("POST", "/v1/trabajos?tipo=texto", pdf([pagina(numero)] * 40))
            ident = json.loads(b)["id"]
            fin = _esperar_final(cli, ident)
            st, _, b = cli.pedir("GET", f"/v1/trabajos/{ident}/resultado")
            _anotar(eventos, "plazo_pdf40", st, b, numero, estado=fin.get("estado"),
                    parcial=bool((fin.get("resultado") or {}).get("parcial")))
            cli.pedir("DELETE", f"/v1/trabajos/{ident}")
    except Exception as exc:  # noqa: BLE001 - se anota: la prueba lo reporta
        eventos.append({"que": "excepcion", "http": 0, "error": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        cli.cerrar()


def _restos_raiz(srv: ServicioReal) -> list[str]:
    vivos = {r.tmp.name for r in srv.gestor._ranuras if r.tmp is not None} | {".pid"}
    try:
        return sorted(p.name for p in srv.gestor.raiz.iterdir() if p.name not in vivos)
    except OSError:
        return []


def _esperar_quieto(srv: ServicioReal, plazo: float = 120.0) -> dict:
    limite = time.monotonic() + plazo
    while time.monotonic() < limite:
        r = srv.gestor.resumen()
        if (not r["en_cola"] and not r["en_curso"] and not r["reservados"]
                and r["trabajadores_listos"] == r["trabajadores"] and not _restos_raiz(srv)):
            return r
        time.sleep(0.5)
    return srv.gestor.resumen()


def correr_carga_http(tmp: Path, oleadas: int = 3, clientes: int = 20, **pisar) -> dict:
    """Corre la carga mixta y devuelve lo observado (sin afirmar: la prueba decide)."""
    informe = {"time_wait_inicio": esperar_time_wait(), "oleadas": []}
    contador = Contador()
    cfg = {"trabajadores": 2, "cola": 32, "plazo": 10, "tasa": 0, "precalentar": True, **pisar}
    srv = ServicioReal(tmp, **cfg)
    raiz = srv.gestor.raiz
    pids_vistos: set[int] = set()
    informe["mem_padre_inicio_mb"] = memoria_privada_mb(os.getpid())
    try:
        monitor = ClienteKeepAlive(srv.cfg.puerto, contador)
        for _ in range(oleadas):
            eventos = [[] for _ in range(clientes)]
            hilos = [threading.Thread(target=cliente_mixto, args=(i, srv.cfg.puerto, contador, eventos[i]))
                     for i in range(clientes)]
            t0 = time.monotonic()
            for h in hilos:
                h.start()
            salud_durante = []
            while any(h.is_alive() for h in hilos):
                st, _, _ = monitor.pedir("GET", "/salud")
                salud_durante.append(st)
                for h in hilos:
                    h.join(0.1)
                time.sleep(1.0)
            resumen = _esperar_quieto(srv)
            pids = srv.gestor.pids()
            pids_vistos.update(pids)
            st_salud, _, _ = monitor.pedir("GET", "/salud")
            informe["oleadas"].append({
                "segundos": round(time.monotonic() - t0, 1), "eventos": eventos, "resumen": resumen,
                "salud": st_salud, "salud_durante": sorted(set(salud_durante)),
                "restos": _restos_raiz(srv), "pids": pids,
                "mem_padre_mb": memoria_privada_mb(os.getpid()),
                "mem_trabajadores_mb": [memoria_privada_mb(p) for p in pids],
                "descendientes": descendientes(os.getpid()),
                "contadores": dict(srv.gestor.metricas.contadores)})
        monitor.cerrar()
    finally:
        srv.cerrar()
    limite = time.monotonic() + 30
    while time.monotonic() < limite and (descendientes(os.getpid()) or raiz.exists()):
        time.sleep(1)
    informe.update(conexiones=contador.n, descendientes_final=descendientes(os.getpid()),
                   raiz_existe=raiz.exists(), pids_vistos=sorted(pids_vistos), time_wait_fin=time_wait())
    return informe


# ----------------------------------------------------------------- MCP por stdio (sin sockets)

RAIZ_REPO = Path(__file__).resolve().parents[1]


class ClienteMcp:
    """``legere-mcp`` en un subproceso; un hilo lee las respuestas y las guarda por id."""

    def __init__(self, raiz: Path, base_tmp: Path, plazo: int = 10):
        base_tmp.mkdir(parents=True, exist_ok=True)
        self.base_tmp = base_tmp
        self._err = open(base_tmp / "mcp_stderr.txt", "wb")
        entorno = {**os.environ, "LEGERE_SERVICIO_TMP": str(base_tmp)}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "legereocr.servicio.mcp_stdio", "--raiz", str(raiz), "--plazo", str(plazo)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, cwd=str(RAIZ_REPO), env=entorno)
        self.respuestas: dict = {}
        self._cond = threading.Condition()
        self._escritura = threading.Lock()
        self._lector = threading.Thread(target=self._leer, daemon=True)
        self._lector.start()

    def _leer(self):
        for linea in self.proc.stdout:
            m = json.loads(linea)
            with self._cond:
                self.respuestas.setdefault(m.get("id"), []).append((time.monotonic(), m))
                self._cond.notify_all()

    def enviar(self, *mensajes):
        datos = b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in mensajes)
        with self._escritura:
            self.proc.stdin.write(datos)
            self.proc.stdin.flush()

    def esperar(self, ids, plazo: float = 300.0) -> bool:
        limite = time.monotonic() + plazo
        with self._cond:
            while not all(i in self.respuestas for i in ids):
                resto = limite - time.monotonic()
                if resto <= 0:
                    return False
                self._cond.wait(min(resto, 1.0))
        return True

    def llamar(self, ident, herramienta: str, argumentos: dict) -> dict:
        return {"jsonrpc": "2.0", "id": ident, "method": "tools/call",
                "params": {"name": herramienta, "arguments": argumentos}}

    def raiz_servicio(self) -> Path | None:
        return next(iter(sorted(self.base_tmp.glob("legere-servicio-*"))), None)

    def cerrar(self, plazo: float = 90.0) -> int | None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            return self.proc.wait(plazo)
        except subprocess.TimeoutExpired:
            self.proc.kill()   # el proceso es nuestro (PID guardado al lanzarlo)
            return None
        finally:
            self._err.close()


def cancelar(ident) -> dict:
    return {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": ident}}


def texto_mcp(respuesta: dict) -> tuple[bool | None, str]:
    """(isError, texto) de una respuesta tools/call; (None, mensaje) si fue un error JSON-RPC."""
    if "error" in respuesta:
        return None, str(respuesta["error"].get("message"))
    r = respuesta["result"]
    return r.get("isError"), "".join(c.get("text", "") for c in r.get("content", []))


def preparar_raiz_mcp(raiz: Path) -> None:
    raiz.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(NUMEROS):
        (raiz / f"c{i:02d}.png").write_bytes(png(pagina(n)))
    for i in range(0, 20, 5):
        (raiz / f"grande{i:02d}.png").write_bytes(png(pagina(NUMEROS[i], 3400, 4400, 140)))
    (raiz / "basura.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"basura" * 300)
    for i in range(20):
        if i % 5 in (3, 4):
            (raiz / f"largo{i:02d}.pdf").write_bytes(pdf([pagina(NUMEROS[i])] * 40))


def _restos_mcp(raiz_servicio: Path | None) -> list[str]:
    """Entradas de la raíz del servicio MCP que no son la marca ni el TEMP de su único trabajador."""
    if raiz_servicio is None or not raiz_servicio.exists():
        return []
    nombres = sorted(p.name for p in raiz_servicio.iterdir() if p.name != ".pid")
    tmps = [n for n in nombres if n.startswith("tmp-")]
    return [n for n in nombres if not n.startswith("tmp-")] + tmps[1:]


def correr_carga_mcp(tmp: Path, oleadas: int = 3, pendientes: int = 100) -> dict:
    """Oleadas de 20 llamadas mezcladas (propias, grande, inválidas, canceladas, con plazo) y una ráfaga de
    ``pendientes`` llamadas para el tope de 64. Devuelve lo observado."""
    raiz = tmp / "docs"
    preparar_raiz_mcp(raiz)
    cli = ClienteMcp(raiz, tmp / "servicio")
    informe: dict = {"oleadas": []}
    ids = iter(range(1, 10 ** 6))
    try:
        cli.enviar({"jsonrpc": "2.0", "id": 0, "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "carga"}}})
        assert cli.esperar([0], 240), "el MCP no respondió initialize"
        for _ in range(oleadas):
            plan: dict = {}
            mensajes, cancelados = [], []

            def agregar(i, que, herramienta, argumentos):
                ident = next(ids)
                plan[ident] = (i, que)
                mensajes.append(cli.llamar(ident, herramienta, argumentos))
                return ident
            for i in range(20):
                agregar(i, "ocr", "ocr", {"ruta": f"c{i:02d}.png"})
                rol = i % 5
                if rol == 0:
                    agregar(i, "grande", "markdown", {"ruta": f"grande{i:02d}.png"})
                elif rol == 2:
                    agregar(i, "basura", "ocr", {"ruta": "basura.png"})
                    agregar(i, "fuera", "ocr", {"ruta": sys.executable})
                elif rol == 3:
                    cancelados.append(agregar(i, "cancelado", "ocr", {"ruta": f"largo{i:02d}.pdf"}))
                elif rol == 4:
                    agregar(i, "plazo", "ocr", {"ruta": f"largo{i:02d}.pdf"})
            t0 = time.monotonic()
            cli.enviar(*mensajes)
            time.sleep(0.2)
            cli.enviar(*[cancelar(c) for c in cancelados])
            completo = cli.esperar([k for k in plan if k not in cancelados], 600)
            cli.esperar(cancelados, 60)
            servicio = cli.raiz_servicio()
            limite = time.monotonic() + 30
            while _restos_mcp(servicio) and time.monotonic() < limite:
                time.sleep(0.5)
            desc = descendientes(cli.proc.pid)
            eventos = []
            for ident, (i, que) in plan.items():
                rs = cli.respuestas.get(ident, [])
                if not rs:
                    eventos.append({"id": ident, "i": i, "que": que, "respuestas": 0})
                    continue
                es_error, texto = texto_mcp(rs[0][1])
                vistos = numeros_en(texto) if es_error is False else set()
                eventos.append({"id": ident, "i": i, "que": que, "respuestas": len(rs), "error": es_error,
                                "propio": NUMEROS[i] in vistos, "ajenos": sorted(vistos - {NUMEROS[i]}),
                                "inicio": texto[:60] if es_error is not False else "",
                                "segundos": round(rs[0][0] - t0, 1)})
            informe["oleadas"].append({"completo": completo, "eventos": eventos, "restos": _restos_mcp(servicio),
                                       "descendientes": desc,
                                       "mem_mb": {p: memoria_privada_mb(p) for p in [cli.proc.pid, *desc]}})
        # ráfaga para el tope de pendientes
        rafaga = {next(ids): i % 20 for i in range(pendientes)}
        cli.enviar(*[cli.llamar(k, "ocr", {"ruta": f"c{i:02d}.png"}) for k, i in rafaga.items()])
        cli.esperar(list(rafaga), 900)
        ocupado, bien, cruzados, otros = 0, 0, [], []
        for k, i in rafaga.items():
            rs = cli.respuestas.get(k, [])
            if len(rs) != 1:
                otros.append((k, len(rs)))
                continue
            m = rs[0][1]
            if "error" in m and m["error"].get("code") == -32000:
                ocupado += 1
                continue
            es_error, texto = texto_mcp(m)
            vistos = numeros_en(texto)
            if es_error is False and NUMEROS[i] in vistos and not (vistos - {NUMEROS[i]}):
                bien += 1
            else:
                cruzados.append((k, es_error, texto[:80]))
        informe["rafaga"] = {"ocupado": ocupado, "bien": bien, "cruzados": cruzados, "otros": otros}
        informe["raiz_servicio"] = str(cli.raiz_servicio())
    finally:
        pid = cli.proc.pid
        informe["codigo_salida"] = cli.cerrar()
    limite = time.monotonic() + 30
    while time.monotonic() < limite and (descendientes(pid) or cli.raiz_servicio()):
        time.sleep(1)
    informe.update(descendientes_final=descendientes(pid), raiz_final=str(cli.raiz_servicio()))
    return informe


# ----------------------------------------------------------------- temporales de nombre fijo (rápidas)

def _docx(ruta: Path) -> None:
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Contrato 202600000926")
    d.save(str(ruta))


def test_word_alternativas_no_pisa_ni_se_lleva_un_tmp_ajeno(tmp_path):
    """Antes: ``_anotar_alternativas`` escribía en ``<destino>.tmp`` de nombre fijo y lo renombraba: un archivo del
    usuario con ese nombre se sobrescribía y desaparecía."""
    import zipfile

    from legereocr.salidas import word
    destino = tmp_path / "informe.docx"
    _docx(destino)
    ajeno = tmp_path / "informe.docx.tmp"
    ajeno.write_bytes(b"archivo del usuario")
    word._anotar_alternativas(destino, {"Fuente Rara": ("Arial", "sans")})
    assert ajeno.read_bytes() == b"archivo del usuario"
    with zipfile.ZipFile(destino) as z:
        assert b"Fuente Rara" in z.read("word/fontTable.xml")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["informe.docx", "informe.docx.tmp"]


def test_word_alternativas_simultaneas_en_el_mismo_directorio(tmp_path):
    """Dos documentos distintos anotados a la vez en la misma carpeta: ambos válidos y sin temporales sueltos."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    from legereocr.salidas import word
    destinos = [tmp_path / f"d{i}.docx" for i in range(8)]
    for d in destinos:
        _docx(d)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda d: word._anotar_alternativas(d, {f"Fuente {d.stem}": ("Arial", "sans")}), destinos))
    for d in destinos:
        with zipfile.ZipFile(d) as z:
            assert z.testzip() is None and f"Fuente {d.stem}".encode() in z.read("word/fontTable.xml")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(d.name for d in destinos)


def test_maquetar_no_acumula_estado_global_entre_llamadas():
    """Antes: ``_ajustar_renglones`` añadía un booleano a la lista global ``_AJ_OK`` por cada párrafo de dos o más
    renglones y, sin el ajuste ``fit`` (que es solo de medición), nadie la vaciaba: crecía sin fin en un proceso
    largo (servicio, lote)."""
    pytest.importorskip("PIL")
    from legereocr.salidas import maqueta
    from tests.test_maqueta import ESC, _acta
    pag, img, figs = _acta()
    maqueta.maquetar(pag, [], figs, esc=ESC, imagen=img)
    antes = len(maqueta._AJ.ok)
    for _ in range(4):
        maqueta.maquetar(pag, [], figs, esc=ESC, imagen=img)
    assert len(maqueta._AJ.ok) <= max(antes, 1), f"{antes} -> {len(maqueta._AJ.ok)}"


def test_word_alternativas_dos_escrituras_simultaneas_del_mismo_destino(tmp_path):
    """Antes: las dos escrituras usaban el mismo ``<destino>.tmp``: una se llevaba el temporal de la otra
    (FileNotFoundError) o Windows negaba el reemplazo (PermissionError). Ahora gana la última y el archivo es válido."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    from legereocr.salidas import word
    destino = tmp_path / "mismo.docx"
    _docx(destino)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda k: word._anotar_alternativas(destino, {f"Fuente {k}": ("Arial", "sans")}), range(24)))
    with zipfile.ZipFile(destino) as z:
        assert z.testzip() is None and b"Fuente " in z.read("word/fontTable.xml")
    assert [p.name for p in tmp_path.iterdir()] == ["mismo.docx"]


# ----------------------------------------------------------------- MCP: cancelación de lo que aún no empezó

def test_mcp_cancelar_una_llamada_que_espera_hilo_no_la_ejecuta(tmp_path):
    """Antes: ``notifications/cancelled`` solo miraba ``_en_vuelo``; una llamada aceptada que aún esperaba uno de los
    4 hilos no estaba ahí, la cancelación se ignoraba y su OCR corría entero (medido en carga real: las 4 llamadas
    canceladas de cada oleada devolvieron su resultado completo)."""
    from legereocr.servicio.cola import Gestor
    from legereocr.servicio.config import Configuracion
    from legereocr.servicio.mcp_stdio import ServidorMcp
    from tests import servicio_falsos as falsos

    dentro = tmp_path / "docs"
    dentro.mkdir()
    (dentro / "lento.png").write_bytes(falsos.cuerpo("DORMIR:1.5"))
    g = Gestor(Configuracion(trabajadores=1, cola=8, plazo=30, tmp=str(tmp_path / "srv"), precalentar=False),
               procesador=f"{falsos.__name__}:procesar", iniciador=f"{falsos.__name__}:iniciar")
    assert g.iniciar(esperar=60)
    try:
        srv = ServidorMcp(g, [Path(os.path.realpath(dentro))])
        llamadas = [{"jsonrpc": "2.0", "id": k, "method": "tools/call",
                     "params": {"name": "ocr", "arguments": {"ruta": "lento.png"}}} for k in range(1, 7)]
        lineas = [*llamadas, cancelar(5), cancelar(6)]
        entrada = io.BytesIO(b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in lineas))
        salida = io.BytesIO()
        srv.atender(entrada, salida)   # vuelve tras responder todo (shutdown con espera)
        respuestas = {r["id"]: r for r in map(json.loads, salida.getvalue().splitlines())}
        assert sorted(respuestas) == [1, 2, 3, 4, 5, 6]
        for k in (1, 2, 3, 4):
            assert respuestas[k]["result"]["isError"] is False
        for k in (5, 6):
            es_error, texto = texto_mcp(respuestas[k])
            assert es_error is True and texto.startswith("cancelado"), (k, texto)
        assert g.metricas.contadores.get("admitidos_total") == 4   # las canceladas no llegaron a la cola
        assert not srv._aceptadas and not srv._canceladas and not srv._en_vuelo
    finally:
        g.cerrar(gracia=1)


# ----------------------------------------------------------------- cargas reales (lentas, con modelos)

ESPERADOS_HTTP = {"sinc_texto": {200}, "sinc_grande": {200, 504}, "asinc_pdf6": {200}, "png_basura": {422},
                  "sin_firma": {415}, "vacio": {400}, "pdf7_sinc": {413}, "cancelado": {409, 404}, "plazo_pdf40": {200, 504}}


@pytest.mark.slow
def test_http_carga_mixta_sin_cruces_ni_restos(tmp_path):
    """20 clientes keep-alive x 3 oleadas (síncronos propios, grandes, inválidos, cancelados, plazo): cada cliente
    recibe SU número, el servicio sigue sano y no quedan procesos, temporales ni memoria creciente."""
    inf = correr_carga_http(tmp_path, oleadas=3)
    assert inf["conexiones"] <= MAX_CONEXIONES
    for o in inf["oleadas"]:
        eventos = [e for cliente in o["eventos"] for e in cliente]
        assert len(eventos) == 20 + 4 * 1 + 4 * 1 + 4 * 4 + 4 * 1 + 4 * 1
        for e in eventos:
            assert e["que"] in ESPERADOS_HTTP and e["http"] in ESPERADOS_HTTP[e["que"]], e
            assert not e["ajenos"], e
            if e["esperar_numero"] or (e["http"] == 200 and e["que"] == "sinc_grande"):
                assert e["propio"], e
        r = o["resumen"]
        assert (r["en_cola"], r["en_curso"], r["reservados"], r["guardados"]) == (0, 0, 0, 0)
        assert o["salud"] == 200 and o["salud_durante"] == [200] and not o["restos"]
        assert sorted(o["descendientes"]) == sorted(o["pids"])
    assert not inf["descendientes_final"] and not inf["raiz_existe"]
    trab = [sum(o["mem_trabajadores_mb"]) for o in inf["oleadas"]]
    assert trab[-1] - trab[0] < 200, trab


@pytest.mark.slow
def test_mcp_carga_mixta_sin_cruces_y_tope_de_pendientes(tmp_path):
    """Lo mismo por ``legere-mcp`` (stdio, sin sockets) y una ráfaga de 100 llamadas contra el tope de 64."""
    from legereocr.servicio.mcp_stdio import MAX_PENDIENTES
    inf = correr_carga_mcp(tmp_path, oleadas=3, pendientes=100)
    for o in inf["oleadas"]:
        assert o["completo"] and not o["restos"] and len(o["descendientes"]) >= 1
        for e in o["eventos"]:
            assert e["respuestas"] == 1, e
            assert not e.get("ajenos"), e
            if e["que"] in ("ocr", "grande", "plazo"):
                assert e["error"] is False and e["propio"], e
            elif e["que"] in ("basura", "fuera"):
                assert e["error"] is True, e
            else:
                assert e["error"] is True and e["inicio"].startswith("cancelado"), e
    assert inf["rafaga"] == {"ocupado": 100 - MAX_PENDIENTES, "bien": MAX_PENDIENTES, "cruzados": [], "otros": []}
    assert inf["codigo_salida"] == 0 and not inf["descendientes_final"] and inf["raiz_final"] == "None"
