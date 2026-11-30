"""Peso de cada sesión ONNX (RAM tras crearla y tras la 1a inferencia) y tiempo de carga (frío/caché de grafo)."""
from __future__ import annotations
import tempfile
import os
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _comun as C
import numpy as np
C.salida_utf8()

def main():
    from legereocr.motores.sesiones import crear_sesion
    from legereocr.perfiles import resolver_perfil
    perfil = resolver_perfil(sys.argv[1] if len(sys.argv) > 1 else "maximo", modelos_dir=C.RAIZ / "modelos")
    perfil.arena = (sys.argv[2] != "0") if len(sys.argv) > 2 else perfil.arena
    modelos = [("ori_pagina", "PP-LCNet_x1_0_doc_ori.onnx", (1, 3, 224, 224)),
               ("ori_linea", "ch_PP-LCNet_x0_25_textline_ori.onnx", (4, 3, 80, 160)),
               ("det_mobile", "ch_PP-OCRv5_det_mobile.onnx", (1, 3, 1600, 1248)),
               ("det_server", "ch_PP-OCRv5_det_server.onnx", (1, 3, 1600, 1248)),
               ("rec", "latin_PP-OCRv5_rec_mobile.onnx", (24, 3, 48, 320)),
               ("layout", "pp_doclayout_s.onnx", None), ("slanet", "slanet_plus.onnx", None)]
    filas = []
    base = C.memoria_proceso()["privado_mb"]
    print("base", base, "arena", perfil.arena)
    for nombre, arch, forma in modelos:
        w0 = C.memoria_proceso()["privado_mb"]
        t = time.perf_counter(); s = crear_sesion(C.RAIZ / "modelos" / arch, perfil); tc = time.perf_counter() - t
        w1 = C.memoria_proceso()["privado_mb"]
        fila = {"modelo": nombre, "tamano_mb": round((C.RAIZ / "modelos" / arch).stat().st_size / 2**20, 1),
                "carga_s": round(tc, 2), "ws_tras_crear_mb": round(w1 - w0, 1)}
        if forma:
            x = np.random.default_rng(0).normal(0, .8, forma).astype(np.float32)
            nom = s.get_inputs()[0].name
            s.run(None, {nom: x}); w2 = C.memoria_proceso()["privado_mb"]
            fila["ws_tras_1a_inferencia_mb"] = round(w2 - w1, 1)
        filas.append(fila); print(fila, flush=True)
    print("total ws", C.memoria_proceso())
    json.dump({"filas": filas, "total": C.memoria_proceso(), "arena": perfil.arena}, open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(tempfile.gettempdir(), "rend", "mem_sesiones.json"), "w"))
main()
