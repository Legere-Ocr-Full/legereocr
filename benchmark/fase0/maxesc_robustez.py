r"""Robustez del defecto de `maximo` (regiones + solape; sin variables de entorno de escalada): nativas limpias, paginas en blanco, lote de 4 workers.

Uso: maxesc_robustez.py LISTA.json   (LISTA = ["ruta de imagen", ...]; imagenes que SI disparan la escalada, para el lote)
Todo sintetico salvo LISTA (que el llamador elige). Salida: una linea PASA/FALLA por comprobacion, codigo 1 si falla alguna.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
_CONS = {k: os.environ[k] for k in os.environ if k in ("LEGERE_MODELOS", "LEGERE_NIVEL2_TIEMPO_MAX_S")}
for k in [k for k in os.environ if k.startswith("LEGERE_")]:
    del os.environ[k]
os.environ.update(_CONS)
os.environ["LEGERE_ARENA"] = "0"

FALLAS: list[str] = []


def comprobar(nombre: str, ok: bool, detalle: str = "") -> None:
    print(("PASA  " if ok else "FALLA ") + nombre + (f"  [{detalle}]" if detalle else ""), flush=True)
    if not ok:
        FALLAS.append(nombre)


def pdf_nativo(ruta: Path, paginas: int = 3) -> None:
    """PDF con capa de texto nativa (Helvetica), escrito a mano: sin dependencias."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(paginas))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {paginas} >>")
    for i in range(paginas):
        flujo = "BT /F1 12 Tf 60 740 Td 16 TL " + " ".join(
            f"(Pagina {i + 1} linea {j + 1} informe mensual de supervision del contrato) '" for j in range(40)) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
                    f"/Resources << /Font << /F1 {3 + 2 * paginas} 0 R >> >> >>")
        objs.append(f"<< /Length {len(flujo)} >>\nstream\n{flujo}\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out, offs = b"%PDF-1.4\n", []
    for n, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{n} 0 obj\n{o}\nendobj\n".encode("latin-1")
    xr = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offs).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xr}\n%%EOF\n".encode()
    ruta.write_bytes(out)


def texto_pagina(pg) -> str:
    return "\n".join(l.texto for l in pg.lineas if l.texto)


def main() -> int:
    import cv2
    import legereocr
    from legereocr import Legere
    print("legereocr:", legereocr.__file__, flush=True)
    lista = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else []
    tmp = Path(tempfile.mkdtemp(prefix="maxesc_"))
    L = Legere(perfil="maximo")
    comprobar("el perfil lleva la escalada por regiones con solape",
              bool(L.perfil.escalar) and L.perfil.escalar_modo == "regiones" and L.perfil.escalar_compuerta == "solape")
    # 1. nativa limpia
    pn = tmp / "nativa.pdf"
    pdf_nativo(pn)
    doc = L.analizar(pn)
    esc = [bool(p.diagnostico.get("escalada_intentada")) for p in doc.paginas]
    comprobar("PDF nativo limpio: no dispara", len(doc.paginas) == 3 and not any(esc), f"paginas={len(doc.paginas)} disparos={sum(esc)}")
    # 2. paginas en blanco
    rng = np.random.default_rng(7)
    blancos = {"blanco": np.full((1650, 1275, 3), 255, np.uint8),
               "negro": np.zeros((1650, 1275, 3), np.uint8),
               "ruido_tenue": np.clip(250 + rng.normal(0, 2, (1650, 1275, 3)), 0, 255).astype(np.uint8),
               "mota": np.full((1650, 1275, 3), 255, np.uint8)}
    cv2.circle(blancos["mota"], (600, 800), 30, (180, 180, 180), -1)
    for nombre, img in blancos.items():
        ruta = tmp / f"{nombre}.png"
        cv2.imwrite(str(ruta), img)
        try:
            pg = L.analizar(ruta).paginas[0]
            comprobar(f"pagina {nombre}: sin fallo ni disparo", not pg.diagnostico.get("escalada_intentada"),
                      f"lineas={len(pg.lineas)}")
        except Exception as exc:
            comprobar(f"pagina {nombre}: sin fallo ni disparo", False, type(exc).__name__)
    L.cerrar()
    # 3. lote con 4 workers contra secuencial (mismas paginas que SI disparan)
    if lista:
        rutas = [Path(r) for r in lista]
        S = Legere(perfil="maximo", workers=1)
        sec = [texto_pagina(S.analizar(r).paginas[0]) for r in rutas]
        disp = sum(bool(S.analizar(r).paginas[0].diagnostico.get("escalada_intentada")) for r in rutas[:3])
        S.cerrar()
        P = Legere(perfil="maximo", workers=4)
        res = P.analizar_lote(rutas)
        par = [texto_pagina(r.documento.paginas[0]) if r.documento else None for r in res]
        comprobar(f"lote 4 workers: texto identico al secuencial en {len(rutas)} paginas", sec == par,
                  f"distintas={sum(a != b for a, b in zip(sec, par))} disparos_en_las_3_primeras={disp}")
        P.cerrar()
    return 1 if FALLAS else 0


if __name__ == "__main__":
    sys.exit(main())
