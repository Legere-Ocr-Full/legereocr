"""Paso 3: envía las páginas a las APIs (o, con --simular, estima el costo SIN red). Biblioteca estándar.

    # estimación sin red (usa los tokenizadores públicos si hay `tokenizers` y VLM_TOKENIZADORES):
    python -I -X utf8 benchmark/comparativa/vlm_api/correr.py --simular
    # prueba de humo: 2 páginas por pila (una T1 y una T2)
    python -I -X utf8 benchmark/comparativa/vlm_api/correr.py --humo
    # corrida completa (reanudable: la caché local es por (pila, página); no se paga dos veces)
    python -I -X utf8 benchmark/comparativa/vlm_api/correr.py

Variables: VLM_TRABAJO (carpeta de trabajo), VLM_ENV (archivo con DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, MIMO_API_KEY,
MIMO_BASE_URL; una clave vacía cuenta como ausente), VLM_TOKENIZADORES (solo --simular; carpeta con qwen36/ y qwen3/).

Reglas: temperatura 0, sin thinking, reintentos con espera ante 429/5xx, tope de gasto sobre el ``usage`` ACUMULADO
(15 USD por defecto; al alcanzarlo se detiene y lo dice). NUNCA se imprime ni se guarda una clave ni una cabecera.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402


class TopeAlcanzado(Exception):
    pass


class ErrorSolicitud(Exception):
    def __init__(self, estado: int, resumen: str):
        super().__init__(f"HTTP {estado}: {resumen}")
        self.estado = estado


# --------------------------------------------------------------------------------------------------
def cargar_env() -> dict[str, str]:
    """Lee VLM_ENV (KEY=VALUE por línea). Devuelve solo las claves con valor no vacío; jamás se imprime."""
    ruta = os.environ.get("VLM_ENV")
    out: dict[str, str] = {}
    if ruta and Path(ruta).is_file():
        for linea in Path(ruta).read_text(encoding="utf8").splitlines():
            linea = linea.strip()
            if not linea or linea.startswith("#") or "=" not in linea:
                continue
            k, v = linea.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:
                out[k.strip()] = v
    return out


def proveedores_listos(env: dict[str, str]) -> dict[str, tuple[str, str]]:
    return {p: (env[k], env[b]) for p, (k, b) in comun.PROVEEDORES.items() if env.get(k) and env.get(b)}


def llamar(cred: tuple[str, str], pila: dict, mensajes: list, max_tokens: int) -> tuple[dict, float, int]:
    """POST /chat/completions con reintentos. Devuelve (respuesta JSON, latencia del intento bueno, intentos)."""
    clave, base = cred
    cuerpo = {"model": pila["modelo"], "messages": mensajes, "temperature": 0, "max_tokens": max_tokens,
              **pila.get("extra", {})}
    datos = json.dumps(cuerpo).encode("utf8")
    espera = 2.0
    for intento in range(1, 9):
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=datos, method="POST",
                                     headers={"Authorization": f"Bearer {clave}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                return json.loads(r.read().decode("utf8")), time.perf_counter() - t0, intento
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                ra = e.headers.get("Retry-After")
                time.sleep(min(90.0, float(ra) if ra and ra.replace(".", "", 1).isdigit() else espera))
                espera = min(90.0, espera * 2)
                continue
            cuerpo_err = e.read().decode("utf8", "replace")[:200].replace(clave, "***")
            raise ErrorSolicitud(e.code, cuerpo_err)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(espera)
            espera = min(90.0, espera * 2)
    raise ErrorSolicitud(0, "reintentos agotados")


def mensajes_de(item: dict, pila: dict, t: Path, ocr: dict | None) -> list:
    if pila["modalidad"] == "imagen":
        b64 = base64.b64encode((t / item["vlm"]).read_bytes()).decode("ascii")
        texto = comun.prompt(item["tarea"], item["banco"], "imagen")
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
            {"type": "text", "text": texto}]}]
    texto = comun.prompt(item["tarea"], item["banco"], "texto", comun.ocr_entrada(item["tarea"], ocr))
    return [{"role": "user", "content": texto}]


class Gasto:
    def __init__(self, t: Path, tope: float):
        self.tope, self.lock = tope, threading.Lock()
        self.total = sum(json.loads(f.read_text(encoding="utf8")).get("usd", 0.0) for f in (t / "cache").glob("*/*.json")
                         if not f.name.startswith("_"))

    def verificar(self) -> None:
        with self.lock:
            if self.total >= self.tope:
                raise TopeAlcanzado(f"tope de {self.tope:.2f} USD alcanzado (gastado {self.total:.4f})")

    def sumar(self, usd: float) -> None:
        with self.lock:
            self.total += usd


def trabajar(t: Path, item: dict, nombre: str, creds: dict, gasto: Gasto, errores: list) -> str:
    pila = comun.PILAS[nombre]
    carpeta = t / "cache" / nombre
    destino = carpeta / f"{item['id']}.json"
    if destino.exists():
        return "cache"
    if (carpeta / "_NO_ACEPTA_IMAGEN").exists():
        return "omitida"
    gasto.verificar()
    ocr = json.loads((t / "ocr" / f"{item['id']}.json").read_text(encoding="utf8")) if pila["modalidad"] == "texto" else None
    try:
        resp, lat, intentos = llamar(creds[pila["proveedor"]], pila, mensajes_de(item, pila, t, ocr),
                                     comun.MAX_TOKENS[item["tarea"]])
    except ErrorSolicitud as e:
        errores.append({"pila": nombre, "id": item["id"], "error": str(e)})
        if nombre == "e_qwen37_img" and e.estado == 400 and not any(carpeta.glob("*.json")):
            carpeta.mkdir(parents=True, exist_ok=True)
            (carpeta / "_NO_ACEPTA_IMAGEN").write_text(str(e), encoding="utf8")
            return "no_acepta_imagen"
        return "error"
    ch = (resp.get("choices") or [{}])[0]
    contenido = (ch.get("message") or {}).get("content") or ""
    if isinstance(contenido, list):
        contenido = "".join(c.get("text", "") for c in contenido if isinstance(c, dict))
    usage = resp.get("usage") or {}
    usd = comun.usd_de_usage(pila["modelo"], usage)
    carpeta.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"texto": contenido, "usage": usage, "usd": usd, "latencia_s": lat, "intentos": intentos,
                                   "modelo": pila["modelo"], "fin": ch.get("finish_reason"), "ts": time.time()},
                                  ensure_ascii=False), encoding="utf8")
    gasto.sumar(usd)
    return "ok"


def orden_de_trabajo(man: list[dict], pilas: list[str]) -> list[tuple[dict, str]]:
    """Página-mayor e intercalando bancos, para que un corte por tope deje cobertura pareja."""
    por_banco: dict[str, list[dict]] = {}
    for m in man:
        por_banco.setdefault(m["banco"], []).append(m)
    ronda, i = [], 0
    while any(i < len(v) for v in por_banco.values()):
        ronda += [v[i] for v in por_banco.values() if i < len(v)]
        i += 1
    return [(m, p) for m in ronda for p in pilas if m["tarea"] in comun.PILAS[p].get("tareas", ("T1", "T2"))]


# --------------------------------------------------------------------------------------------------
class Contador:
    """Cuenta tokens con los tokenizadores públicos (si están) o, si no, con caracteres/3.6 (marcado)."""

    def __init__(self):
        self.tk = {}
        d = os.environ.get("VLM_TOKENIZADORES")
        try:
            from tokenizers import Tokenizer
            for k in ("qwen36", "qwen3"):
                if d and (Path(d) / k / "tokenizer.json").is_file():
                    self.tk[k] = Tokenizer.from_file(str(Path(d) / k / "tokenizer.json"))
        except ImportError:
            pass
        self.exacto = len(self.tk) == 2

    def n(self, texto: str, modelo: str) -> int:
        k = "qwen3" if modelo.startswith("mimo") else "qwen36"
        if k in self.tk:
            return len(self.tk[k].encode(texto, add_special_tokens=False).ids)
        return round(len(texto) / 3.6)


def simular(t: Path, man: list[dict], pilas: list[str]) -> dict:
    c = Contador()
    filas, total = {}, 0.0
    for item, nombre in orden_de_trabajo(man, pilas):
        pila = comun.PILAS[nombre]
        modelo = pila["modelo"]
        if not modelo:
            continue
        verdad = json.loads((t / "verdad" / f"{item['id']}.json").read_text(encoding="utf8"))
        if item["tarea"] == "T1":
            salida = c.n(verdad["texto"], modelo)
        elif item["banco"] == "cord":
            salida = round(1.3 * c.n(json.dumps(dict(verdad["hojas"]), ensure_ascii=False), modelo))
        else:
            salida = round(1.3 * c.n(json.dumps(verdad["pares"], ensure_ascii=False), modelo))
        if pila["modalidad"] == "imagen":
            entrada = (comun.tokens_imagen(item["w_vlm"], item["h_vlm"], comun.MAX_PIX_DEFECTO)
                       + c.n(comun.prompt(item["tarea"], item["banco"], "imagen"), modelo))
        else:
            ocr = json.loads((t / "ocr" / f"{item['id']}.json").read_text(encoding="utf8"))
            entrada = c.n(comun.prompt(item["tarea"], item["banco"], "texto", comun.ocr_entrada(item["tarea"], ocr)), modelo)
        usd = comun.usd_de_usage(modelo, {"prompt_tokens": entrada, "completion_tokens": salida})
        f = filas.setdefault(nombre, {"paginas": 0, "entrada": 0, "salida": 0, "usd": 0.0, "por_tarea": {}})
        f["paginas"] += 1
        f["entrada"] += entrada
        f["salida"] += salida
        f["usd"] += usd
        f["por_tarea"][item["tarea"]] = f["por_tarea"].get(item["tarea"], 0.0) + usd
        total += usd
    res = {"tokens_exactos": c.exacto, "total_usd": total, "pilas": filas, "tope_usd": comun.TOPE_USD,
           "nota": "salida estimada = longitud de la verdad (T1) o 1.3x el JSON de la verdad (T2); sin reintentos"}
    (t / "simulacion.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simular", action="store_true", help="estima tokens y costo sin red")
    ap.add_argument("--humo", action="store_true", help="2 páginas por pila (una T1 y una T2) y para")
    ap.add_argument("--pilas", default=",".join(comun.PILAS_API))
    ap.add_argument("--tope-usd", type=float, default=comun.TOPE_USD)
    ap.add_argument("--hilos", type=int, default=4)
    a = ap.parse_args()
    t = comun.trabajo()
    man = comun.cargar_manifiesto(t)
    pilas = [p for p in a.pilas.split(",") if p]

    if a.simular:
        r = simular(t, man, pilas)
        print(f"tokens exactos: {r['tokens_exactos']}")
        for n, f in r["pilas"].items():
            print(f"{n:18s} pags={f['paginas']:4d} entrada={f['entrada']:9d} salida={f['salida']:8d} USD={f['usd']:.3f} "
                  f"({', '.join(f'{k} {v:.3f}' for k, v in f['por_tarea'].items())})")
        print(f"TOTAL estimado: {r['total_usd']:.2f} USD (tope {r['tope_usd']:.2f})")
        return 0

    creds = proveedores_listos(cargar_env())
    faltan = sorted({comun.PILAS[p]["proveedor"] for p in pilas} - set(creds))
    if faltan:
        print("faltan claves/URL con valor para:", ", ".join(faltan), "(VLM_ENV). No se envía nada.")
        return 2
    if a.humo:
        uno = [next(m for m in man if m["tarea"] == "T1"), next(m for m in man if m["banco"] == "cord")]
        trabajos = [(m, p) for m in uno for p in pilas]
    else:
        trabajos = orden_de_trabajo(man, pilas)
    gasto, errores, conteo = Gasto(t, a.tope_usd), [], {}
    print(f"gasto previo en caché: {gasto.total:.4f} USD; tope {a.tope_usd:.2f}", flush=True)

    def uno_a_uno(par):
        try:
            return trabajar(t, par[0], par[1], creds, gasto, errores)
        except TopeAlcanzado as e:
            return "tope:" + str(e)

    with ThreadPoolExecutor(1 if a.humo else a.hilos) as ex:
        for i, r in enumerate(ex.map(uno_a_uno, trabajos), 1):
            conteo[r.split(":")[0]] = conteo.get(r.split(":")[0], 0) + 1
            if r.startswith("tope:"):
                print("PARO:", r[5:], flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
            if i % 20 == 0:
                print(f"[{i}/{len(trabajos)}] gastado {gasto.total:.3f} USD", flush=True)
    (t / "errores.json").write_text(json.dumps(errores, indent=1), encoding="utf8")
    print("resultado:", conteo, f"| gastado {gasto.total:.4f} USD | errores {len(errores)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
