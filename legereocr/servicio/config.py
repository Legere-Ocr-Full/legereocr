"""Configuración del servicio (``LEGERE_SERVICIO_PUERTO`` y demás, ``LEGERE_MCP_RAICES``).

Misma política que ``limites.py``: un valor inválido no cambia el comportamiento en
silencio, se avisa y rige el valor por defecto. Lo que compromete la seguridad no se
corrige solo: escuchar fuera de 127.0.0.1 sin token, o un token corto, impide arrancar.
"""

from __future__ import annotations

import ipaddress
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

_log = logging.getLogger("legereocr.servicio")

TOKEN_MINIMO = 16
HOSTS_LOCALES = ("127.0.0.1", "localhost", "[::1]", "::1")


class ConfigError(ValueError):
    """La configuración del servicio es insegura o inválida: el servicio no arranca."""


def _entero(var: str, defecto: int, minimo: int = 0) -> int:
    crudo = os.environ.get(var, "").strip()
    if not crudo:
        return defecto
    try:
        valor = int(crudo)
    except ValueError:
        _log.warning("%s=%r no es un entero; se usa %d", var, crudo, defecto)
        return defecto
    if valor < minimo:
        _log.warning("%s=%d es menor que %d; se usa %d", var, valor, minimo, defecto)
        return defecto
    return valor


def _lista(var: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in os.environ.get(var, "").split(",") if p.strip())


def es_local(host: str) -> bool:
    """True si ``host`` es una dirección de loopback (o ``localhost``)."""
    if host.strip("[]") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _leer_token() -> str | None:
    archivo = os.environ.get("LEGERE_SERVICIO_TOKEN_ARCHIVO", "").strip()
    if archivo:
        try:
            return Path(archivo).read_text(encoding="utf-8").strip() or None
        except OSError as exc:
            raise ConfigError(f"no se pudo leer LEGERE_SERVICIO_TOKEN_ARCHIVO ({type(exc).__name__})") from None
    return os.environ.get("LEGERE_SERVICIO_TOKEN", "").strip() or None


@dataclass
class Configuracion:
    host: str = "127.0.0.1"
    puerto: int = 8765
    token: str | None = field(default=None, repr=False)
    trabajadores: int = 1           # procesos con modelos cargados
    cola: int = 32                  # trabajos esperando (además de los que están en curso)
    plazo: int = 300                # segundos de ejecución por trabajo
    plazo_subida: int = 60          # segundos para recibir el cuerpo
    plazo_cabeceras: int = 10       # segundos para que una conexión complete las cabeceras (slowloris); 0 = sin plazo
    plazo_arranque: int = 180       # segundos para que un trabajador cargue modelos
    max_cuerpo: int = 64 * 1024 * 1024
    sinc_paginas: int = 5           # páginas máximas del modo síncrono
    max_lote: int = 32
    reciclar_trabajos: int = 200
    reciclar_mb: int = 3072         # memoria privada tras un trabajo que dispara el reciclado
    tope_mb: int = 8192             # tope duro por trabajador (job object de Windows); 0 = sin tope
    retencion: int = 900            # segundos que se guarda un resultado terminado
    max_guardados: int = 10000      # trabajos terminados guardados a la vez (se expulsan los más viejos)
    max_guardados_cliente: int = 2000   # ídem por cliente (IPv4 o /64)
    max_disco: int = 4096 * 1024 * 1024
    tasa: int = 300                 # peticiones por minuto y cliente; 0 = sin límite
    conexiones: int = 64            # conexiones simultáneas (uvicorn limit_concurrency)
    apagado: int = 30               # segundos de gracia para los trabajos en curso al apagar
    gracia_cancelar: int = 5        # segundos para que un trabajo cancelado en curso pare solo; 0 = matar
    hosts: tuple[str, ...] = ()     # cabeceras Host extra admitidas ("*" = cualquiera)
    tmp: str | None = None
    perfil: str = "auto"
    modelos: str | None = None
    precalentar: bool = True

    @classmethod
    def desde_entorno(cls, **pisar) -> "Configuracion":
        mb = 1024 * 1024
        cfg = cls(
            host=os.environ.get("LEGERE_SERVICIO_HOST", "").strip() or "127.0.0.1",
            puerto=_entero("LEGERE_SERVICIO_PUERTO", 8765, 1),
            token=_leer_token(),
            trabajadores=_entero("LEGERE_SERVICIO_TRABAJADORES", 1, 1),
            cola=_entero("LEGERE_SERVICIO_COLA", 32, 0),
            plazo=_entero("LEGERE_SERVICIO_PLAZO", 300, 1),
            plazo_subida=_entero("LEGERE_SERVICIO_PLAZO_SUBIDA", 60, 1),
            plazo_cabeceras=_entero("LEGERE_SERVICIO_PLAZO_CABECERAS", 10, 0),
            max_cuerpo=_entero("LEGERE_SERVICIO_MAX_CUERPO_MB", 64, 1) * mb,
            sinc_paginas=_entero("LEGERE_SERVICIO_SINC_PAGINAS", 5, 1),
            max_lote=_entero("LEGERE_SERVICIO_MAX_LOTE", 32, 1),
            reciclar_trabajos=_entero("LEGERE_SERVICIO_RECICLAR_TRABAJOS", 200, 0),
            reciclar_mb=_entero("LEGERE_SERVICIO_RECICLAR_MB", 3072, 0),
            tope_mb=_entero("LEGERE_SERVICIO_TOPE_MB", 8192, 0),
            retencion=_entero("LEGERE_SERVICIO_RETENCION", 900, 1),
            max_guardados=_entero("LEGERE_SERVICIO_MAX_GUARDADOS", 10000, 1),
            max_guardados_cliente=_entero("LEGERE_SERVICIO_MAX_GUARDADOS_CLIENTE", 2000, 1),
            max_disco=_entero("LEGERE_SERVICIO_MAX_DISCO_MB", 4096, 1) * mb,
            tasa=_entero("LEGERE_SERVICIO_TASA", 300, 0),
            conexiones=_entero("LEGERE_SERVICIO_CONEXIONES", 64, 1),
            apagado=_entero("LEGERE_SERVICIO_APAGADO", 30, 0),
            gracia_cancelar=_entero("LEGERE_SERVICIO_GRACIA_CANCELAR", 5, 0),
            hosts=_lista("LEGERE_SERVICIO_HOSTS"),
            tmp=os.environ.get("LEGERE_SERVICIO_TMP", "").strip() or None,
        )
        cfg = replace(cfg, **{k: v for k, v in pisar.items() if v is not None})
        cfg.validar()
        return cfg

    def validar(self) -> None:
        """Falla cerrado: nada de servicio expuesto sin token ni token adivinable."""
        if self.token is not None and len(self.token) < TOKEN_MINIMO:
            raise ConfigError(f"el token debe tener al menos {TOKEN_MINIMO} caracteres")
        if not es_local(self.host) and not self.token:
            raise ConfigError(
                f"escuchar en {self.host} (fuera de 127.0.0.1) exige token: "
                "defina LEGERE_SERVICIO_TOKEN o LEGERE_SERVICIO_TOKEN_ARCHIVO")
        if self.trabajadores < 1 or self.cola < 0:
            raise ConfigError("trabajadores debe ser >= 1 y cola >= 0")
        if self.max_guardados < 1 or self.max_guardados_cliente < 1:
            raise ConfigError("max_guardados y max_guardados_cliente deben ser >= 1")

    def hosts_permitidos(self) -> frozenset[str] | None:
        """Valores admitidos de la cabecera Host (anti DNS rebinding); None = cualquiera."""
        if "*" in self.hosts:
            return None
        base = set(HOSTS_LOCALES) | {self.host} | set(self.hosts)
        return frozenset(base | {f"{h}:{self.puerto}" for h in base})


def _privilegiado() -> bool:
    """True si el proceso corre como administrador (Windows) o root (POSIX)."""
    try:
        if os.name == "nt":
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        return os.geteuid() == 0
    except Exception:  # noqa: BLE001 - un aviso nunca impide arrancar
        return False


def avisos_despliegue(cfg: "Configuracion", privilegiado: bool | None = None) -> list[str]:
    """Lo que la documentación pide al desplegar y el código no puede imponer: se avisa al arrancar."""
    avisos = []
    if not cfg.token:
        avisos.append(f"servicio sin token: cualquier proceso o usuario de esta máquina con acceso a "
                      f"{cfg.host}:{cfg.puerto} puede usarlo y, con un id, leer resultados")
    if not es_local(cfg.host):
        avisos.append(f"escucha en {cfg.host} sin TLS: el token y los documentos viajan en claro; "
                      "póngalo detrás de un proxy inverso con TLS")
    if "*" in cfg.hosts:
        avisos.append("LEGERE_SERVICIO_HOSTS=* desactiva la defensa contra DNS rebinding")
    if _privilegiado() if privilegiado is None else privilegiado:
        avisos.append("el servicio corre como administrador/root: úselo con una cuenta sin privilegios "
                      "(un fallo en un parser tendría los permisos de esa cuenta)")
    return avisos


def raices_mcp(valores: list[str] | None = None) -> list[Path]:
    """Raíces permitidas del servidor MCP (argumentos o ``LEGERE_MCP_RAICES``), ya resueltas."""
    crudas = list(valores or []) or [p for p in os.environ.get("LEGERE_MCP_RAICES", "").split(os.pathsep) if p.strip()]
    raices = []
    for cruda in crudas:
        real = Path(os.path.realpath(cruda.strip()))
        if not real.is_dir():
            raise ConfigError(f"la raíz permitida no es una carpeta existente: {cruda}")
        raices.append(real)
    return raices
