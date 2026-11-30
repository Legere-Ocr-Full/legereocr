"""Línea base PaddleOCR sobre el corpus fase0 — el head-to-head real contra LegereOCR.

Corre PaddleOCR (paddlepaddle CPU en el venv SEPARADO .venv-paddle) sobre TODO el corpus
con ground truth, en dos configuraciones, y guarda por imagen el TEXTO completo y el
TIEMPO. El CER/WER NO se calcula aquí: lo hace la síntesis con benchmark/fase0/metricas.py
para garantizar igualdad de condiciones con LegereOCR.

Uso (SIEMPRE con el python de .venv-paddle):
  .venv-paddle\\Scripts\\python.exe benchmark\\fase0\\correr_paddle.py --config espejo
  .venv-paddle\\Scripts\\python.exe benchmark\\fase0\\correr_paddle.py --config mejor
  .venv-paddle\\Scripts\\python.exe benchmark\\fase0\\correr_paddle.py --config espejo --subconjunto --tanda 2
  .venv-paddle\\Scripts\\python.exe benchmark\\fase0\\correr_paddle.py --ensamblar

Configuraciones (modelos idénticos a los de la integración de referencia: PP-OCRv5_mobile_det +
latin_PP-OCRv5_mobile_rec):

  espejo  — ESPEJO-REFERENCIA. Réplica fiel de la integración de referencia con PaddleOCR
            + config.py (leídos SOLO LECTURA el 2026-06-10):
              * FLAGS_use_mkldnn=0 antes de importar paddle + enable_mkldnn=False
                (sin eso paddle 3.3 falla en CPU Windows — bug oneDNN, REPRODUCIDO aquí).
              * use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False.
              * Cap del lado largo a 2200 px (OCR_MAX_SIDE_PX) con LANCZOS + re-encode PNG
                (réplica de _capar_lado_largo).
              * predict por RUTA de archivo, no array (la vía array segfaultea en Windows).

  mejor   — PADDLE-MEJOR. Misma familia de modelos con su mejor pie razonable en CPU:
              * use_doc_orientation_classify=True y use_textline_orientation=True.
              * Imagen a resolución COMPLETA (sin cap): en el humo detecta 69 líneas
                vs 56 con cap 2200 en gt_001__limpia.
              * use_doc_unwarping=False: UVDoc en CPU es muy costoso y el corpus son
                escaneos planos (sin curvatura) — activarlo solo añade tiempo y riesgo.
              * enable_mkldnn=False FORZADO: con True, paddlepaddle 3.3.1 lanza
                "ConvertPirAttribute2RuntimeAttribute not support
                [pir::ArrayAttribute<pir::DoubleAttribute>]" en este equipo (mismo bug
                que documenta la integración de referencia) — incidencia registrada en el JSON final.

Robustez: salida incremental JSONL reanudable (si paddle revienta, relanzar continúa
donde iba); un marcador "_en_curso" identifica la imagen que mató al proceso y la
registra como incidencia en vez de reintentarla para siempre. Tiempos: wall (perf_counter)
y CPU del proceso (psutil) por imagen — la relación delata contención de CPU si otra
carga corrió en paralelo. RAM pico por corrida: peak_wset del proceso (Windows).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# DEBE ir antes de importar paddle (lo lee al cargar el runtime). Aplica a AMBAS configs:
# en 'espejo' es réplica de la integración de referencia; en 'mejor' es obligatorio porque oneDNN está roto
# en paddlepaddle 3.3.1 + Windows CPU (verificado en este equipo el 2026-06-10).
if os.environ.get("PP_MKLDNN") != "1":
    os.environ.setdefault("FLAGS_use_mkldnn", "0")

RAIZ = Path(__file__).resolve().parent  # benchmark/fase0
CORPUS = RAIZ / "corpus"
MANIFEST = CORPUS / "manifest.json"

CAP_LADO_REFERENCIA = 2200  # OCR_MAX_SIDE_PX (default) en la configuración de la integración de referencia

MODELOS = {
    "det": "PP-OCRv5_mobile_det",
    "rec": "latin_PP-OCRv5_mobile_rec",
    # Auxiliares que PaddleOCR 3.6 resuelve por defecto al activar cada etapa (config 'mejor'):
    "doc_ori": "PP-LCNet_x1_0_doc_ori",
    "textline_ori": "PP-LCNet_x1_0_textline_ori",
}

CONFIGS = {
    "espejo": {
        "nombre": "espejo_contratos",
        "descripcion": "Réplica fiel de la integración de referencia: mobile det+rec latin, sin orientación/"
                       "unwarping/textline, mkldnn off, cap 2200 px LANCZOS, predict por ruta.",
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "cap_lado_px": CAP_LADO_REFERENCIA,
    },
    "v6": {
        "nombre": "paddle_v6_defecto",
        "descripcion": "PaddleOCR 3.7.x con su pipeline POR DEFECTO (PP-OCRv6 medium det+rec, switches de "
                       "orientacion/unwarping como vengan por defecto), imagen completa, mkldnn off "
                       "(bug oneDNN paddle 3.3.1 Windows). Venv <venv-paddle-std>.",
        "defaults": True,
        "use_doc_orientation_classify": None,
        "use_doc_unwarping": None,
        "use_textline_orientation": None,
        "cap_lado_px": 0,
    },
    "v6sinuv": {
        "nombre": "paddle_v6_sin_unwarping",
        "descripcion": "Igual que 'v6' (pipeline por defecto de PaddleOCR 3.7, PP-OCRv6 medium det+rec, "
                       "orientacion de documento y de linea por defecto) pero con use_doc_unwarping=False: "
                       "UVDoc a resolucion completa tarda ~100 s/pag en CPU (medido) y el corpus es plano. "
                       "mkldnn off.",
        "defaults": True,
        "use_doc_orientation_classify": None,
        "use_doc_unwarping": False,
        "use_textline_orientation": None,
        "cap_lado_px": 0,
    },
    "servidor": {
        "nombre": "paddle_servidor",
        "descripcion": "La config MAS FUERTE justa contra Legere 'maximo': PP-OCRv5_server_det + rec "
                       "latin (el unico rec latino que publica Paddle), orientacion de documento y de "
                       "linea ON (defaults de PaddleOCR 3.x), resolucion completa, resto de parametros "
                       "del detector en sus defaults. Unwarping off (corpus plano; UVDoc carisimo en "
                       "CPU). mkldnn off (bug oneDNN paddle 3.3.1 Windows).",
        "det": "PP-OCRv5_server_det",
        "use_doc_orientation_classify": True,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
        "cap_lado_px": 0,
    },
    "mejor": {
        "nombre": "paddle_mejor",
        "descripcion": "Mismos modelos con orientación de documento y de línea activadas, "
                       "resolución completa. Unwarping off (corpus plano, UVDoc carísimo en CPU); "
                       "mkldnn off forzado (bug oneDNN paddle 3.3.1 Windows).",
        "use_doc_orientation_classify": True,
        "use_doc_unwarping": False,
        "use_textline_orientation": True,
        "cap_lado_px": 0,  # sin cap
    },
}

# Subconjunto FIJO para repetibilidad de tiempos (estratificado: nativo/sintético × niveles).
SUBCONJUNTO = [
    "gt_001__limpia",
    "gt_005__fuerte",
    "gt_012__media",
    "gt_024__leve",
    "gt_033__limpia",   # sintética
    "gt_043__fuerte",   # sintética
]

INCIDENCIA_ONEDNN = (
    "oneDNN/mkldnn INUTILIZABLE en este equipo con paddlepaddle 3.3.1 (Windows CPU): "
    "enable_mkldnn=True lanza NotImplementedError 'ConvertPirAttribute2RuntimeAttribute not "
    "support [pir::ArrayAttribute<pir::DoubleAttribute>]' en el primer predict (reproducido "
    "el 2026-06-10 con benchmark/fase0/_humo_paddle2.py --mkldnn). Es el MISMO bug que "
    "documenta la integración de referencia con PaddleOCR — ambas configs corren con "
    "enable_mkldnn=False, como corre Paddle en producción en ese proyecto."
)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def cargar_trabajo() -> list[dict]:
    """Lista de imágenes del corpus en orden determinista: (clave, id, nivel, ruta, gt)."""
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    trabajo = []
    for item in man["items"]:
        for nivel in ("limpia", "leve", "media", "fuerte"):
            var = item["variantes"].get(nivel)
            if not var:
                continue
            trabajo.append({
                "clave": f"{item['id']}__{nivel}",
                "id": item["id"],
                "nivel": nivel,
                "archivo": var["archivo"],
                "ruta": str(CORPUS / var["archivo"]),
                "gt": item["gt"],
            })
    return trabajo


def capar_lado_largo(ruta: str, cap: int) -> tuple[str, bool]:
    """Réplica de _capar_lado_largo de la integración de referencia sobre una ruta: si el lado mayor supera
    `cap`, reescala con LANCZOS y re-encodea PNG a un temporal. Devuelve (ruta_a_usar,
    es_temporal)."""
    if not cap:
        return ruta, False
    from PIL import Image
    with Image.open(ruta) as im:
        m = max(im.size)
        if m <= cap:
            return ruta, False
        fac = cap / float(m)
        im2 = im.resize((int(im.size[0] * fac), int(im.size[1] * fac)), Image.LANCZOS)
    fh = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    try:
        im2.save(fh, format="PNG")
    finally:
        fh.close()
    return fh.name, True


def texto_de_resultado(res) -> tuple[str, int]:
    """Extracción de texto IDÉNTICA a _texto_de_resultado de la integración de referencia (líneas no vacías
    de rec_texts unidas con \\n). Devuelve (texto, n_lineas)."""
    lineas: list[str] = []
    for page in res or []:
        if isinstance(page, dict):
            lineas += page.get("rec_texts") or []
        elif isinstance(page, list):  # compat formato antiguo
            for item in page:
                try:
                    lineas.append(item[1][0])
                except Exception:  # noqa: BLE001
                    pass
    no_vacias = [t for t in lineas if t]
    return "\n".join(no_vacias), len(no_vacias)


def _imagen_calentamiento() -> str:
    """PNG sintético temporal para calentar kernels SIN tocar los tiempos del corpus."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (900, 500), "white")
    dr = ImageDraw.Draw(im)
    for i, txt in enumerate([
        "Calentamiento de kernels 0123456789",
        "ÁÉÍÓÚ ñ Ñ — contrato N.º 202600000926",
        "El veloz murciélago hindú comía feliz cardillo y kiwi.",
    ]):
        dr.text((30, 60 + 120 * i), txt, fill="black")
    fh = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    im.save(fh, format="PNG")
    fh.close()
    return fh.name


def _rutas_salida(config: str, subconjunto: bool, tanda: int) -> tuple[Path, Path, Path]:
    """(jsonl, meta, marcador_en_curso) para una corrida."""
    if subconjunto:
        base = f"repetibilidad_{config}_t{tanda}"
    else:
        base = f"resultados_paddle_{config}"
    base += os.environ.get("PP_SUFIJO", "")
    salida = Path(os.environ.get("PP_SALIDA_DIR") or RAIZ)
    return salida / f"{base}.jsonl", salida / f"{base}_meta.json", salida / f"_en_curso_{base}.txt"


def construir_ocr(cfg: dict, mkldnn: bool = False):
    """PaddleOCR segun la config. Con ``defaults`` no fija modelos (pipeline por defecto de la version)."""
    from paddleocr import PaddleOCR
    kw = dict(enable_mkldnn=mkldnn,
              use_doc_orientation_classify=cfg["use_doc_orientation_classify"],
              use_doc_unwarping=cfg["use_doc_unwarping"],
              use_textline_orientation=cfg["use_textline_orientation"])
    if not cfg.get("defaults"):
        kw["text_detection_model_name"] = cfg.get("det", MODELOS["det"])
        kw["text_recognition_model_name"] = MODELOS["rec"]
    if os.environ.get("PP_DET_LADO"):  # "1600:max" -> text_det_limit_side_len / text_det_limit_type
        lado, tipo = os.environ["PP_DET_LADO"].split(":")
        kw["text_det_limit_side_len"], kw["text_det_limit_type"] = int(lado), tipo
    # Camino de inferencia (comparativa): PP_MKLDNN=1 (oneDNN), PP_ENGINE=onnxruntime|paddle_static,
    # PP_HILOS=N (cpu_threads), PP_HPI=1 (alto rendimiento).
    if os.environ.get("PP_MKLDNN") == "1":
        kw["enable_mkldnn"] = True
    if os.environ.get("PP_ENGINE"):
        kw["engine"] = os.environ["PP_ENGINE"]
    if os.environ.get("PP_HILOS"):
        kw["cpu_threads"] = int(os.environ["PP_HILOS"])
    if os.environ.get("PP_HPI") == "1":
        kw["enable_hpi"] = True
    if os.environ.get("PP_ORT_HILOS"):  # hilos intra-op de ONNX Runtime (engine=onnxruntime)
        kw["engine_config"] = {"intra_op_num_threads": int(os.environ["PP_ORT_HILOS"]),
                               "inter_op_num_threads": 1}
    return PaddleOCR(**kw)


def correr(config: str, subconjunto: bool, tanda: int, limite: int, rehacer_errores: bool, paso: int = 1) -> int:
    cfg = CONFIGS[config]
    jsonl, meta_path, marcador = _rutas_salida(config, subconjunto, tanda)

    trabajo = None if os.environ.get("PP_TRABAJO") else cargar_trabajo()
    if os.environ.get("PP_TRABAJO"):  # lista [{clave,id,nivel,ruta,gt}] de un corpus ajeno (p. ej. publico)
        trabajo = json.loads(Path(os.environ["PP_TRABAJO"]).read_text(encoding="utf-8"))
        for t in trabajo:
            t.setdefault("archivo", Path(t["ruta"]).name)
    if subconjunto:
        trabajo = [t for t in trabajo if t["clave"] in SUBCONJUNTO]
    if limite:
        trabajo = trabajo[:limite]
    if paso > 1:
        trabajo = trabajo[::paso]

    # Reanudación: claves ya registradas (con o sin error) no se repiten.
    hechas: dict[str, dict] = {}
    if jsonl.exists():
        for linea in jsonl.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            try:
                d = json.loads(linea)
                hechas[d["clave"]] = d
            except json.JSONDecodeError:
                continue  # línea cortada por un crash: se rehace esa clave
    if rehacer_errores:
        hechas = {k: v for k, v in hechas.items() if "error" not in v}

    # Si la corrida anterior murió a mitad de una imagen (crash nativo: no hay excepción
    # Python), el marcador delata cuál fue → se registra como incidencia y NO se reintenta.
    if marcador.exists():
        clave_muerta = marcador.read_text(encoding="utf-8").strip()
        if clave_muerta and clave_muerta not in hechas:
            d = {
                "clave": clave_muerta,
                "error": "el proceso paddle murió procesando esta imagen (crash nativo presunto: "
                         "sin excepción Python). Registrada y saltada.",
                "fecha": _utcnow(),
            }
            with jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            hechas[clave_muerta] = d
        marcador.unlink(missing_ok=True)

    pendientes = [t for t in trabajo if t["clave"] not in hechas]
    print(f"[{config}{' subconjunto t' + str(tanda) if subconjunto else ''}] "
          f"{len(trabajo)} imágenes, {len(hechas)} hechas, {len(pendientes)} pendientes",
          flush=True)
    if not pendientes:
        if not meta_path.exists():  # no pisar la meta real de la corrida que sí trabajó
            _escribir_meta(meta_path, config, cfg, subconjunto, tanda, jsonl,
                           carga_s=0.0, calentamiento_s=[], completa=True)
        return 0

    import psutil
    proc = psutil.Process()

    t0 = time.perf_counter()
    from paddleocr import PaddleOCR
    ocr = construir_ocr(cfg)
    carga_s = time.perf_counter() - t0

    # Calentamiento (2 pasadas sobre una imagen sintética ajena al corpus).
    calent = _imagen_calentamiento()
    calentamiento_s = []
    try:
        for _ in range(0 if os.environ.get("PP_SIN_CALENTAR") == "1" else 2):
            t0 = time.perf_counter()
            ocr.predict(calent)
            calentamiento_s.append(round(time.perf_counter() - t0, 3))
    finally:
        os.unlink(calent)
    print(f"carga modelo {carga_s:.1f}s; calentamiento {calentamiento_s}", flush=True)

    n_err = 0
    with jsonl.open("a", encoding="utf-8") as fh:
        for i, item in enumerate(pendientes):
            marcador.write_text(item["clave"], encoding="utf-8")
            reg: dict = {"clave": item["clave"], "id": item["id"], "nivel": item["nivel"],
                         "archivo": item["archivo"]}
            try:
                t_prep0 = time.perf_counter()
                ruta_uso, es_tmp = capar_lado_largo(item["ruta"], cfg["cap_lado_px"])
                t_prep = time.perf_counter() - t_prep0
                cpu0 = proc.cpu_times()
                reg["inicio_ts"] = round(time.time(), 3)
                t0 = time.perf_counter()
                try:
                    res = ocr.predict(ruta_uso)
                finally:
                    if es_tmp:
                        os.unlink(ruta_uso)
                wall = time.perf_counter() - t0
                reg["fin_ts"] = round(time.time(), 3)
                cpu1 = proc.cpu_times()
                texto, n_lineas = texto_de_resultado(res)
                reg.update({
                    "texto": texto,
                    "n_lineas": n_lineas,
                    "tiempo_ms": round((t_prep + wall) * 1000, 1),   # lo que paga el pipeline
                    "tiempo_predict_ms": round(wall * 1000, 1),
                    "tiempo_prep_ms": round(t_prep * 1000, 1),       # cap 2200 (0 si no aplica)
                    "cpu_ms": round(((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) * 1000, 1),
                })
            except Exception as exc:  # noqa: BLE001 — el error ES dato del head-to-head
                n_err += 1
                reg["error"] = f"{type(exc).__name__}: {exc}"
            reg["fecha"] = _utcnow()
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            marcador.unlink(missing_ok=True)
            if "error" in reg:
                print(f"  {i + 1}/{len(pendientes)} {item['clave']}: ERROR {reg['error'][:100]}", flush=True)
            else:
                print(f"  {i + 1}/{len(pendientes)} {item['clave']}: {reg['tiempo_ms'] / 1000:.1f}s "
                      f"{reg['n_lineas']} líneas", flush=True)

    _escribir_meta(meta_path, config, cfg, subconjunto, tanda, jsonl,
                   carga_s=carga_s, calentamiento_s=calentamiento_s, completa=True,
                   proceso=proc)
    print(f"[{config}] corrida completa ({n_err} errores registrados)", flush=True)
    return 0


def _escribir_meta(meta_path: Path, config: str, cfg: dict, subconjunto: bool, tanda: int,
                   jsonl: Path, carga_s: float, calentamiento_s: list, completa: bool,
                   proceso=None) -> None:
    import platform
    versiones = {"python": platform.python_version()}
    for mod in ("paddleocr", "paddle", "numpy", "psutil"):
        try:
            versiones[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versiones[mod] = "no importado en este proceso"
    ram_pico_mb = None
    if proceso is not None:
        mi = proceso.memory_info()
        ram_pico_mb = round(getattr(mi, "peak_wset", mi.rss) / 1024 / 1024, 1)
    meta = {
        "config": config,
        "nombre": cfg["nombre"],
        "parametros": {k: v for k, v in cfg.items() if k not in ("nombre", "descripcion")},
        "descripcion": cfg["descripcion"],
        "modelos": ("pipeline por defecto de la version" if cfg.get("defaults") else {**MODELOS, "det": cfg.get("det", MODELOS["det"])}
                    if cfg["use_doc_orientation_classify"] else
                    {"det": cfg.get("det", MODELOS["det"]), "rec": MODELOS["rec"]}),
        "enable_mkldnn": os.environ.get("PP_MKLDNN") == "1",
        "opciones_entorno": {k: os.environ[k] for k in ("PP_MKLDNN", "PP_ENGINE", "PP_HILOS", "PP_HPI", "PP_SUFIJO", "PP_DET_LADO")
                             if k in os.environ},
        "FLAGS_use_mkldnn": os.environ.get("FLAGS_use_mkldnn"),
        "versiones": versiones,
        "carga_modelo_s": round(carga_s, 2),
        "calentamiento_s": calentamiento_s,
        "ram_pico_proceso_mb": ram_pico_mb,
        "subconjunto": subconjunto,
        "tanda": tanda if subconjunto else 1,
        "jsonl": jsonl.name,
        "completa": completa,
        "fecha": _utcnow(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _leer_jsonl(p: Path) -> dict[str, dict]:
    regs: dict[str, dict] = {}
    if not p.exists():
        return regs
    for linea in p.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            try:
                d = json.loads(linea)
                regs[d["clave"]] = d
            except json.JSONDecodeError:
                continue
    return regs


def _agregados(regs: dict[str, dict]) -> dict:
    oks = [r for r in regs.values() if "error" not in r]
    tiempos = [r["tiempo_ms"] for r in oks]
    out = {
        "n_imagenes": len(regs),
        "n_ok": len(oks),
        "n_error": len(regs) - len(oks),
        "tiempo_total_s": round(sum(tiempos) / 1000, 1) if tiempos else 0,
        "tiempo_medio_ms": round(statistics.mean(tiempos), 1) if tiempos else None,
        "tiempo_mediana_ms": round(statistics.median(tiempos), 1) if tiempos else None,
        "tiempo_p95_ms": round(sorted(tiempos)[max(0, int(len(tiempos) * 0.95) - 1)], 1) if tiempos else None,
        "lineas_totales": sum(r["n_lineas"] for r in oks),
    }
    por_nivel = {}
    for nivel in ("limpia", "leve", "media", "fuerte"):
        ts = [r["tiempo_ms"] for r in oks if r.get("nivel") == nivel]
        if ts:
            por_nivel[nivel] = {"n": len(ts), "tiempo_medio_ms": round(statistics.mean(ts), 1)}
    out["por_nivel"] = por_nivel
    return out


def _repetibilidad(config: str, regs_completa: dict[str, dict]) -> dict | None:
    """Compara tiempos del subconjunto fijo: corrida completa (tanda 1) vs tandas 2 y 3."""
    tandas: dict[str, dict[str, float]] = {}
    base = {c: regs_completa[c]["tiempo_ms"] for c in SUBCONJUNTO
            if c in regs_completa and "error" not in regs_completa[c]}
    if base:
        tandas["t1_corrida_completa"] = base
    for t in (2, 3):
        p = RAIZ / f"repetibilidad_{config}_t{t}.jsonl"
        regs = _leer_jsonl(p)
        d = {c: r["tiempo_ms"] for c, r in regs.items() if "error" not in r}
        if d:
            tandas[f"t{t}"] = d
    if len(tandas) < 2:
        return None
    por_clave = {}
    for clave in SUBCONJUNTO:
        vals = [tandas[t][clave] for t in tandas if clave in tandas[t]]
        if len(vals) >= 2:
            media = statistics.mean(vals)
            por_clave[clave] = {
                "tiempos_ms": [round(v, 1) for v in vals],
                "cv_pct": round(100 * statistics.stdev(vals) / media, 1) if media else None,
            }
    cvs = [v["cv_pct"] for v in por_clave.values() if v["cv_pct"] is not None]
    return {
        "subconjunto": SUBCONJUNTO,
        "n_tandas": len(tandas),
        "por_imagen": por_clave,
        "cv_mediano_pct": round(statistics.median(cvs), 1) if cvs else None,
        "cv_max_pct": round(max(cvs), 1) if cvs else None,
    }


def ensamblar() -> int:
    """Funde los JSONL de ambas configs en benchmark/fase0/resultados_paddle.json."""
    import platform
    trabajo = cargar_trabajo()
    salida: dict = {
        "_nota": "Línea base PaddleOCR del head-to-head fase0. El texto por imagen está tal "
                 "cual lo entregaría la integración de referencia (_texto_de_resultado: rec_texts no vacíos unidos "
                 "con \\n). CER/WER se calculan en la síntesis con metricas.py — NO aquí.",
        "fecha": _utcnow(),
        "maquina": {
            "plataforma": platform.platform(),
            "procesador": platform.processor(),
            "nucleos_logicos": os.cpu_count(),
        },
        "configs": {},
        "agregados": {},
        "repetibilidad": {},
        "incidencias": [INCIDENCIA_ONEDNN],
        "resultados": {},
    }
    try:
        import psutil
        salida["maquina"]["ram_total_gb"] = round(psutil.virtual_memory().total / 1024 ** 3, 1)
    except Exception:  # noqa: BLE001
        pass

    regs_por_config: dict[str, dict[str, dict]] = {}
    for config, cfg in CONFIGS.items():
        jsonl, meta_path, _ = _rutas_salida(config, False, 1)
        regs = _leer_jsonl(jsonl)
        regs_por_config[cfg["nombre"]] = regs
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        salida["configs"][cfg["nombre"]] = meta or {"parametros": cfg}
        salida["agregados"][cfg["nombre"]] = _agregados(regs)
        rep = _repetibilidad(config, regs)
        if rep:
            salida["repetibilidad"][cfg["nombre"]] = rep
        for clave, r in regs.items():
            if "error" in r:
                salida["incidencias"].append(f"[{cfg['nombre']}] {clave}: {r['error']}")

    for item in trabajo:
        clave = item["clave"]
        entrada = {"id": item["id"], "nivel": item["nivel"],
                   "archivo": item["archivo"], "gt": item["gt"]}
        for nombre, regs in regs_por_config.items():
            r = regs.get(clave)
            if r is None:
                entrada[nombre] = {"error": "sin resultado (corrida incompleta)"}
            elif "error" in r:
                entrada[nombre] = {"error": r["error"]}
            else:
                entrada[nombre] = {
                    "texto": r["texto"],
                    "tiempo_ms": r["tiempo_ms"],
                    "tiempo_predict_ms": r.get("tiempo_predict_ms"),
                    "tiempo_prep_ms": r.get("tiempo_prep_ms"),
                    "cpu_ms": r.get("cpu_ms"),
                    "n_lineas": r["n_lineas"],
                }
        salida["resultados"][clave] = entrada

    destino = RAIZ / "resultados_paddle.json"
    destino.write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    n_total = len(salida["resultados"])
    print(f"resultados_paddle.json: {n_total} imágenes × {len(CONFIGS)} configs, "
          f"{len(salida['incidencias'])} incidencias", flush=True)
    for nombre, ag in salida["agregados"].items():
        print(f"  {nombre}: {ag['n_ok']}/{ag['n_imagenes']} ok, "
              f"total {ag['tiempo_total_s']}s, medio {ag['tiempo_medio_ms']}ms", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", choices=sorted(CONFIGS), help="configuración a correr")
    ap.add_argument("--subconjunto", action="store_true",
                    help="solo el subconjunto fijo de repetibilidad")
    ap.add_argument("--tanda", type=int, default=1, help="número de tanda (subconjunto)")
    ap.add_argument("--paso", type=int, default=1, help="una de cada N imagenes (subconjunto sistematico)")
    ap.add_argument("--limite", type=int, default=0, help="solo las primeras N imágenes (humo)")
    ap.add_argument("--rehacer-errores", action="store_true",
                    help="reintenta las imágenes registradas con error")
    ap.add_argument("--ensamblar", action="store_true",
                    help="funde los JSONL en resultados_paddle.json")
    args = ap.parse_args()
    if args.ensamblar:
        return ensamblar()
    if not args.config:
        ap.error("se requiere --config o --ensamblar")
    return correr(args.config, args.subconjunto, args.tanda, args.limite, args.rehacer_errores, args.paso)


if __name__ == "__main__":
    sys.exit(main())
