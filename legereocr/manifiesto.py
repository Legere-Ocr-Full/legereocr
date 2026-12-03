"""Manifiesto de integridad: la prueba de qué se procesó, con qué y qué salió.

Un JSON canónico junto a las salidas con: sha256 y tamaño del original y de cada salida, versión de Legere, los
modelos usados con su sha256 (y si coincide con el fijado en ``motores/descarga.py``), el perfil y los parámetros
efectivos y la fecha. Cualquiera puede verificarlo SIN Legere:

* cada archivo: ``sha256sum`` contra ``origen.sha256`` / ``salidas[i].sha256``;
* el manifiesto mismo: ``huella`` = sha256 de su JSON canónico sin los campos ``huella`` y ``firma``
  (``json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))`` en UTF-8).

``huella`` detecta ediciones accidentales del manifiesto; NO es una firma (quien lo edite puede recalcularla).
Para eso, ``firma`` opcional: HMAC-SHA256 con una clave que aporta quien llama (nunca se guarda ni se imprime).

Entrada hostil: un manifiesto ajeno se trata como NO confiable. Los nombres deben ser relativos, sin ``..``,
unidades ni rutas de dispositivo, y el archivo resuelto tiene que quedar DENTRO de la carpeta base; cada archivo
se hashea en bloques con el tope de ``limites.max_bytes``. Por defecto no se escriben rutas absolutas.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import platform
import re
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from legereocr import __version__, limites

FORMATO = "legere-manifiesto/1"
SUFIJO = ".manifiesto.json"
MAX_BYTES_MANIFIESTO = 16 * 1024 * 1024
MAX_ARCHIVOS = 10_000
_CHUNK = 1 << 20
_RESERVADOS = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.IGNORECASE)
_CACHE_SHA: dict[tuple[str, int, int], str] = {}


class ManifiestoError(ValueError):
    """Manifiesto mal formado, hostil o imposible de escribir."""


def sha256_archivo(ruta: str | Path, *, tope: int | None = None) -> tuple[str, int]:
    """(sha256 hexadecimal, bytes) de un archivo, leído en bloques y con el tope de ``limites.max_bytes``."""
    r = Path(ruta)
    n = r.stat().st_size
    limites.verificar_bytes(n, origen=f"archivo «{r.name}»", tope=tope)
    h = hashlib.sha256()
    with open(r, "rb") as f:
        while bloque := f.read(_CHUNK):
            h.update(bloque)
    return h.hexdigest(), n


def _sha_modelo(ruta: Path) -> tuple[str, int]:
    st = ruta.stat()
    clave = (str(ruta), st.st_size, st.st_mtime_ns)
    sha = _CACHE_SHA.get(clave)
    if sha is None:
        sha, _ = sha256_archivo(ruta, tope=0)           # un modelo no es entrada de usuario: sin tope de bytes
        _CACHE_SHA[clave] = sha
    return sha, st.st_size


def _canonico(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def huella_de(manifiesto: dict) -> str:
    sin = {k: v for k, v in manifiesto.items() if k not in ("huella", "firma")}
    return hashlib.sha256(_canonico(sin)).hexdigest()


def _firma_de(manifiesto: dict, clave: bytes) -> str:
    sin = {k: v for k, v in manifiesto.items() if k not in ("firma",)}
    return hmac.new(clave, _canonico(sin), hashlib.sha256).hexdigest()


def _json_seguro(x, absolutas: bool = False):
    """Convierte parámetros a tipos JSON canónicos (dataclasses, tuplas, rutas); lo raro, a texto.

    Salvo ``absolutas``, una ruta absoluta queda reducida a su nombre de archivo (no se filtra la del usuario).
    """
    if is_dataclass(x) and not isinstance(x, type):
        return _json_seguro(asdict(x), absolutas)
    if isinstance(x, dict):
        return {str(k): _json_seguro(v, absolutas) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_json_seguro(v, absolutas) for v in (sorted(x, key=str) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, str) and not absolutas and (os.path.isabs(x) or PureWindowsPath(x).is_absolute()):
        return PureWindowsPath(x).name
    if isinstance(x, Path):
        return x.name
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    if x is None or isinstance(x, (bool, int, str)):
        return x
    return str(x)


def _entorno() -> dict:
    """Variables LEGERE_* activas; los valores que parecen rutas se ocultan."""
    out = {}
    for k, v in sorted(os.environ.items()):
        if k.startswith("LEGERE_") and not k.endswith(("CLAVE", "TOKEN", "SECRETO")):
            out[k] = "<ruta>" if ("\\" in v or "/" in v or ":" in v and len(v) > 2) else v[:80]
    return out


def _nombre_salida(ruta: Path, base: Path | None, absolutas: bool) -> str:
    if absolutas:
        return str(ruta.resolve())
    if base is not None:
        try:
            return ruta.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return ruta.name


def _entrada_archivo(ruta: Path, base: Path | None, absolutas: bool) -> dict:
    if not ruta.is_file():
        raise ManifiestoError(f"«{ruta.name}» no existe o no es un archivo")
    sha, n = sha256_archivo(ruta)
    return {"nombre": _nombre_salida(ruta, base, absolutas), "bytes": n, "sha256": sha}


def modelos_de_perfil(perfil, modelos_dir: str | Path, extra: tuple[str, ...] = ()) -> list[dict]:
    """Modelos del perfil (detección, reconocimiento, orientación) y los ``extra`` con su sha256."""
    from legereocr.motores.descarga import REGISTRO, ruta_modelo
    claves = [perfil.det_modelo, perfil.rec_modelo, "ori_pagina", "ori_linea", *extra]
    vistos, out = set(), []
    for c in claves:
        if c in vistos:
            continue
        vistos.add(c)
        mod = REGISTRO.get(c)
        if mod is None:
            out.append({"clave": c, "rol": None, "archivo": None, "presente": False, "sha256": None, "fijado": None})
            continue
        ruta = ruta_modelo(c, modelos_dir)
        e = {"clave": c, "rol": mod.rol, "archivo": mod.archivo, "presente": ruta.is_file(), "bytes": None,
             "sha256": None, "fijado": None}
        if e["presente"]:
            e["sha256"], e["bytes"] = _sha_modelo(ruta)
            if mod.sha256_conocidos:
                e["fijado"] = e["sha256"] in mod.sha256_conocidos
        out.append(e)
    return out


def crear(origen: str | Path, salidas=(), *, perfil=None, modelos_dir: str | Path | None = None,
          modelos_extra: tuple[str, ...] = (), parametros: dict | None = None, base: str | Path | None = None,
          rutas_absolutas: bool = False, fecha: str | None = None, clave: bytes | None = None) -> dict:
    """Arma el manifiesto en memoria.

    ``base``: carpeta contra la que se relativizan los nombres de las salidas (la del manifiesto); fuera de ella
    queda solo el nombre del archivo. ``fecha``: ISO-8601 UTC fijable (pruebas deterministas); por defecto, ahora.
    ``clave``: bytes de una clave HMAC; si se da, añade ``firma``.
    """
    base_p = Path(base) if base is not None else None
    m: dict = {
        "formato": FORMATO,
        "creado": fecha or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "legere": {"version": __version__, "python": platform.python_version()},
        "origen": _entrada_archivo(Path(origen), None, rutas_absolutas),
        "salidas": [_entrada_archivo(Path(s), base_p, rutas_absolutas) for s in salidas],
        "modelos": [],
        "perfil": None,
        "parametros": _json_seguro(parametros or {}, rutas_absolutas),
        "entorno": _entorno(),
    }
    if perfil is not None:
        m["perfil"] = _json_seguro(perfil, rutas_absolutas)
        from legereocr.perfiles import resolver_dir_modelos  # noqa: F401  (misma resolución que Legere)
        m["modelos"] = modelos_de_perfil(perfil, modelos_dir if modelos_dir is not None else resolver_dir_modelos(),
                                         modelos_extra)
    m["huella"] = huella_de(m)
    if clave:
        m["firma"] = {"algoritmo": "hmac-sha256", "valor": _firma_de(m, clave)}
    return m


def serializar(manifiesto: dict) -> str:
    return json.dumps(manifiesto, sort_keys=True, ensure_ascii=False, indent=1, allow_nan=False) + "\n"


def ruta_por_defecto(primera_salida: str | Path) -> Path:
    p = Path(primera_salida)
    return p.with_name(p.name + SUFIJO)


def escribir(manifiesto: dict, destino: str | Path) -> Path:
    d = Path(destino)
    if not d.parent.is_dir():
        raise ManifiestoError(f"la carpeta de destino «{d.parent.name}» no existe")
    d.write_text(serializar(manifiesto), encoding="utf-8", newline="\n")
    return d


def leer_clave(ruta: str | Path) -> bytes:
    """Clave HMAC de un archivo (nunca se imprime). Máximo 4 KiB, no vacía."""
    r = Path(ruta)
    n = r.stat().st_size
    if not 0 < n <= 4096:
        raise ManifiestoError("el archivo de clave debe pesar entre 1 y 4096 bytes")
    clave = r.read_bytes().strip()
    if not clave:
        raise ManifiestoError("el archivo de clave solo tiene espacios")
    return clave


def manifiesto_para(ocr, origen, salidas, *, parametros=None, destino=None, rutas_absolutas=False,
                    clave: bytes | None = None, extra_modelos: tuple[str, ...] = ()) -> Path:
    """Crea y escribe el manifiesto de una ejecución de ``Legere`` (la usan la CLI y ``Legere.manifiesto``)."""
    salidas = [Path(s) for s in salidas]
    if not salidas:
        raise ManifiestoError("se necesita al menos una salida para el manifiesto")
    dest = Path(destino) if destino else ruta_por_defecto(salidas[0])
    m = crear(origen, salidas, perfil=ocr.perfil, modelos_dir=ocr._modelos_dir, modelos_extra=extra_modelos,
              parametros=parametros, base=dest.parent, rutas_absolutas=rutas_absolutas, clave=clave)
    return escribir(m, dest)


# ------------------------------------------------------------------ verificación


@dataclass
class Verificacion:
    ok: bool
    huella_ok: bool
    firma: str                                  # "valida" | "invalida" | "no_verificada" | "ausente"
    items: list[dict] = field(default_factory=list)   # {rol, nombre, estado, detalle}

    def a_dict(self) -> dict:
        return {"ok": self.ok, "huella_ok": self.huella_ok, "firma": self.firma, "items": self.items}


def _sin_duplicadas(pares: list) -> dict:
    """Un lector que se quede con la primera clave repetida y otro con la última verían dos manifiestos."""
    d = dict(pares)
    if len(d) != len(pares):
        raise ValueError("clave JSON repetida")
    return d


def _nombre_seguro(nombre) -> str | None:
    """Devuelve el nombre si es relativo y sin trucos; si no, None."""
    if not isinstance(nombre, str) or not nombre or len(nombre) > 400 or "\x00" in nombre:
        return None
    if nombre.startswith(("/", "\\")) or PureWindowsPath(nombre).drive or PurePosixPath(nombre).is_absolute():
        return None
    partes = re.split(r"[\\/]", nombre)
    if any(p in ("", ".", "..") or _RESERVADOS.match(p) or p.endswith((" ", ".")) or ":" in p for p in partes):
        return None
    return "/".join(partes)


def _resolver_dentro(base: Path, nombre: str) -> Path | None:
    cand = (base / nombre)
    try:
        r = cand.resolve()
        if not r.is_relative_to(base.resolve()):
            return None
    except (OSError, ValueError):
        return None
    return r


def _verificar_archivo(rol: str, e, base: Path, items: list[dict], *, nombre_forzado: Path | None = None) -> None:
    nombre = e.get("nombre") if isinstance(e, dict) else None
    sha = e.get("sha256") if isinstance(e, dict) else None
    n = e.get("bytes") if isinstance(e, dict) else None
    etiqueta = nombre if isinstance(nombre, str) and len(nombre) < 200 else "?"
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        items.append({"rol": rol, "nombre": etiqueta, "estado": "invalido", "detalle": "sha256 mal formado"})
        return
    if nombre_forzado is not None:
        ruta = nombre_forzado
    else:
        seguro = _nombre_seguro(nombre)
        if seguro is None:
            items.append({"rol": rol, "nombre": etiqueta, "estado": "invalido",
                          "detalle": "nombre absoluto, con «..» o reservado: no se abre"})
            return
        ruta = _resolver_dentro(base, seguro)
        if ruta is None:
            items.append({"rol": rol, "nombre": etiqueta, "estado": "invalido", "detalle": "queda fuera de la carpeta base"})
            return
    if not ruta.is_file():
        items.append({"rol": rol, "nombre": etiqueta, "estado": "faltante", "detalle": "no se encuentra"})
        return
    try:
        real, tam = sha256_archivo(ruta)
    except (OSError, limites.SeguridadError) as exc:
        items.append({"rol": rol, "nombre": etiqueta, "estado": "invalido", "detalle": f"{type(exc).__name__}"})
        return
    if real != sha:
        items.append({"rol": rol, "nombre": etiqueta, "estado": "alterado", "detalle": "el sha256 no coincide"})
    elif isinstance(n, int) and n != tam:
        items.append({"rol": rol, "nombre": etiqueta, "estado": "alterado", "detalle": "el tamaño no coincide"})
    else:
        items.append({"rol": rol, "nombre": etiqueta, "estado": "ok", "detalle": ""})


def verificar(ruta_manifiesto: str | Path, *, base: str | Path | None = None, origen: str | Path | None = None,
              modelos_dir: str | Path | None = None, clave: bytes | None = None) -> Verificacion:
    """Comprueba los archivos de un manifiesto contra disco.

    ``base``: carpeta donde buscar origen y salidas (por defecto, la del manifiesto). ``origen``: ruta explícita
    del original si no está junto al manifiesto. ``modelos_dir``: si se da (o existe el predeterminado), se
    re-hashean los modelos: un modelo presente con otro sha256 es ``alterado``; uno ausente, ``no_verificado``.
    ``ok`` exige huella válida, todos los archivos ``ok`` y ninguna firma inválida; con ``clave``, además, una
    firma válida (quien quita la firma y recalcula la huella no necesita la clave).
    Lanza ``ManifiestoError`` si el manifiesto no se puede leer o no es de este formato.
    """
    r = Path(ruta_manifiesto)
    try:
        n = r.stat().st_size
        if n > MAX_BYTES_MANIFIESTO:
            raise ManifiestoError(f"el manifiesto pesa {n} bytes (tope {MAX_BYTES_MANIFIESTO})")
        datos = json.loads(r.read_text(encoding="utf-8"), object_pairs_hook=_sin_duplicadas)
    except (OSError, ValueError, RecursionError) as exc:   # ValueError: JSON, UTF-8, duplicadas, enteros enormes
        causa = ("no existe el archivo" if isinstance(exc, FileNotFoundError)
                 else "no es un JSON válido en UTF-8" if isinstance(exc, ValueError)
                 else type(exc).__name__)
        raise ManifiestoError(f"no se puede leer el manifiesto '{r.name}': {causa}") from exc
    if not isinstance(datos, dict) or datos.get("formato") != FORMATO:
        raise ManifiestoError(f"no es un manifiesto «{FORMATO}»")
    carpeta = Path(base) if base is not None else r.resolve().parent
    items: list[dict] = []
    salidas = datos.get("salidas")
    if not isinstance(salidas, list) or len(salidas) > MAX_ARCHIVOS:
        raise ManifiestoError("«salidas» inválido")
    try:
        huella_ok = isinstance(datos.get("huella"), str) and hmac.compare_digest(huella_de(datos), datos["huella"])
    except (TypeError, ValueError):
        huella_ok = False
    firma = "ausente"
    f = datos.get("firma")
    if isinstance(f, dict) and isinstance(f.get("valor"), str):
        if clave is None:
            firma = "no_verificada"
        else:
            try:
                firma = "valida" if hmac.compare_digest(_firma_de(datos, clave), f["valor"]) else "invalida"
            except (TypeError, ValueError):
                firma = "invalida"
    _verificar_archivo("origen", datos.get("origen"), carpeta, items,
                       nombre_forzado=Path(origen) if origen is not None else None)
    for e in salidas:
        _verificar_archivo("salida", e, carpeta, items)
    mods = datos.get("modelos")
    if isinstance(mods, list) and len(mods) <= 64:
        if modelos_dir is None:
            from legereocr.perfiles import resolver_dir_modelos
            modelos_dir = resolver_dir_modelos()
        from legereocr.motores.descarga import REGISTRO, ruta_modelo
        for e in mods:
            clave_m = e.get("clave") if isinstance(e, dict) else None
            sha = e.get("sha256") if isinstance(e, dict) else None
            if not isinstance(clave_m, str) or clave_m not in REGISTRO or not isinstance(sha, str):
                items.append({"rol": "modelo", "nombre": str(clave_m)[:60], "estado": "no_verificado",
                              "detalle": "sin sha256 registrado"})
                continue
            ruta = ruta_modelo(clave_m, modelos_dir)
            if not ruta.is_file():
                items.append({"rol": "modelo", "nombre": clave_m, "estado": "no_verificado", "detalle": "no está en esta máquina"})
            else:
                real, _ = sha256_archivo(ruta, tope=0)    # sin el caché: verificar es releer (mismo tamaño y mtime no bastan)
                items.append({"rol": "modelo", "nombre": clave_m, "estado": "ok" if real == sha else "alterado",
                              "detalle": "" if real == sha else "el sha256 del modelo no coincide"})
    malos = [i for i in items if i["estado"] in ("alterado", "faltante", "invalido")]
    ok = huella_ok and not malos and (firma == "valida" if clave is not None else firma != "invalida")
    return Verificacion(ok=ok, huella_ok=bool(huella_ok), firma=firma, items=items)
