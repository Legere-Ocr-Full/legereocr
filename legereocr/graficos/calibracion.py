"""Calibración valor <-> píxel de un eje por ajuste robusto (RANSAC de pares) sobre las marcas leídas por OCR."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np



@dataclass
class Calibracion:
    alfa: float           # pos = alfa * f(valor) + beta ; f = identidad o log10
    beta: float
    log: bool
    inliers: int
    rms: float            # error de ajuste en píxeles
    n_marcas: int         # marcas candidatas
    ids: list[int]        # índices de las etiquetas usadas

    def valor(self, pos: float) -> float:
        v = (pos - self.beta) / self.alfa
        return float(10.0 ** v) if self.log else float(v)

    def pos(self, valor: float) -> float:
        return self.alfa * (math.log10(valor) if self.log else valor) + self.beta

    @property
    def confianza(self) -> float:
        c = 0.95 if self.inliers >= 4 else 0.85 if self.inliers == 3 else 0.55
        if self.rms > 2.0:
            c -= 0.15
        return c


def _ransac(pts: list[tuple[float, float, int]], signo: int, tol: float, log: bool):
    if log:
        pts = [(p, math.log10(v), t) for p, v, t in pts if v > 0]
    mejor = None
    n = len(pts)
    for i in range(n):
        p1, v1, t1 = pts[i]
        for j in range(i + 1, n):
            p2, v2, t2 = pts[j]
            if t1 == t2 or abs(v2 - v1) < 1e-12:
                continue
            a = (p2 - p1) / (v2 - v1)
            if a == 0 or (a > 0) != (signo > 0):
                continue
            b = p1 - a * v1
            ins: dict[int, float] = {}
            for p, v, t in pts:
                r = abs(p - (a * v + b))
                if r <= tol and (t not in ins or r < ins[t]):
                    ins[t] = r
            clave = (len(ins), -sum(ins.values()))
            if mejor is None or clave > mejor[0]:
                mejor = (clave, a, b, set(ins))
    if mejor is None:
        return None
    _, a, b, tids = mejor
    sel: dict[int, tuple[float, float]] = {}
    for p, v, t in pts:
        if t in tids and abs(p - (a * v + b)) <= tol:
            if t not in sel or abs(p - (a * v + b)) < abs(sel[t][0] - (a * sel[t][1] + b)):
                sel[t] = (p, v)
    P = np.array([s[0] for s in sel.values()])
    V = np.array([s[1] for s in sel.values()])
    if len(sel) >= 2:
        A = np.stack([V, np.ones_like(V)], 1)
        a, b = np.linalg.lstsq(A, P, rcond=None)[0]
    rms = float(np.sqrt(np.mean((P - (a * V + b)) ** 2)))
    return Calibracion(float(a), float(b), log, len(sel), rms, 0, sorted(sel))


def calibrar(marcas: list[tuple[float, list[float]]], tol_px: float = 2.5) -> Calibracion | None:
    """``marcas``: ``(posición en px, lecturas posibles)`` con la posición creciendo con el valor. Cada marca
    aporta todas sus lecturas; gana el modelo con más marcas distintas explicadas (lineal, o log10 si explica más)."""
    pts: list[tuple[float, float, int]] = []
    for t, (pos, lecturas) in enumerate(marcas):
        for v in lecturas:
            pts.append((pos, v, t))
    if len({t for _, _, t in pts}) < 2:
        return None
    lin = _ransac(pts, 1, tol_px, False)
    cal = lin
    if len({t for _, _, t in pts}) >= 3:
        lg = _ransac(pts, 1, tol_px, True)
        if lg is not None and lg.inliers >= 3 and (lin is None or lg.inliers > lin.inliers):
            cal = lg
    if cal is None:
        return None
    cal.n_marcas = len(marcas)
    return cal
