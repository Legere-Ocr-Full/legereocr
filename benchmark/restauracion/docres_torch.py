r"""DocRes (MIT) en PyTorch para experimentos: tareas dewarp/appearance/deshadow/deblur.

Corre SOLO en un entorno de experimentos con torch. El producto no depende de torch.
El código del modelo (restormer_arch.py) se copia tal cual de https://github.com/ZZZHANG-jx/DocRes (MIT) a una carpeta
de trabajo; los pesos son docres.safetensors, descargados del proyecto.
Las funciones de «prompt» son las de inference.py del repo, reescritas aquí (no se ejecuta el repo). Licencia MIT de
DocRes: ``licencias/MIT-DocRes.txt``.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, (os.environ.get("LEGERE_DOCRES_RUN") or sys.exit("Falta la variable de entorno LEGERE_DOCRES_RUN (carpeta con restormer_arch.py de DocRes).")))
from restormer_arch import Restormer   # noqa: E402
from safetensors.torch import load_file  # noqa: E402

PESOS = os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "restauracion_docres", "docres.safetensors")


def cargar_modelo():
    m = Restormer(inp_channels=6, out_channels=3, dim=48, num_blocks=[2, 3, 3, 4], num_refinement_blocks=4,
                  heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias",
                  dual_pixel_task=True)
    st = load_file(PESOS)
    st = {(k[7:] if k.startswith("module.") else k): v for k, v in st.items()}
    m.load_state_dict(st)
    return m.eval().float()


def _pad8(im):
    h, w = im.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        im = cv2.copyMakeBorder(im, ph, 0, pw, 0, cv2.BORDER_REPLICATE)
    return im, ph, pw


def _bg_prompt(img):
    h, w = img.shape[:2]
    g = cv2.resize(img, (1024, 1024))
    pl = []
    for p in cv2.split(g):
        bg = cv2.medianBlur(cv2.dilate(p, np.ones((7, 7), np.uint8)), 21)
        diff = 255 - cv2.absdiff(p, bg)
        pl.append(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8UC1))
    return cv2.resize(cv2.merge(pl), (w, h))


def _bg_img(img):
    h, w = img.shape[:2]
    g = cv2.resize(img, (1024, 1024))
    bgs = [cv2.medianBlur(cv2.dilate(p, np.ones((7, 7), np.uint8)), 21) for p in cv2.split(g)]
    return cv2.resize(cv2.merge(bgs), (w, h))


def _deblur_prompt(img):
    x = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0)); y = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1))
    hf = cv2.cvtColor(cv2.addWeighted(x, .5, y, .5, 0), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(hf, cv2.COLOR_GRAY2BGR)


@torch.no_grad()
def _run(m, im6):
    t = torch.from_numpy((im6 / 255.0).transpose(2, 0, 1)).unsqueeze(0).float()
    return m(t)


def restaurar(m, img, tarea, max_lado=None):
    import os
    max_lado = max_lado or int(os.environ.get('DOCRES_MAX_LADO', '1024'))
    """img BGR uint8 -> BGR uint8 (mismo tamaño)."""
    h, w = img.shape[:2]
    if tarea in ("appearance", "deshadow"):
        prompt = _bg_prompt(img) if tarea == "appearance" else _bg_img(img)
        in_im = np.concatenate((img, prompt), -1)
        if max(h, w) < max_lado:
            in_im, ph, pw = _pad8(in_im)
        else:
            in_im = cv2.resize(in_im, (max_lado, max_lado))
        pred = np.clip(_run(m, in_im)[0].permute(1, 2, 0).numpy(), 0, 1)
        pred = (pred * 255).astype(np.uint8)
        if max(h, w) < max_lado:
            return pred[ph:, pw:]
        pred[pred == 0] = 1
        sm = cv2.resize(cv2.resize(img, (max_lado, max_lado)).astype(float) / pred.astype(float), (w, h))
        sm[sm == 0] = 1e-5
        return np.clip(img.astype(float) / sm, 0, 255).astype(np.uint8)
    if tarea == "deblur":
        im, ph, pw = _pad8(img)
        in_im = np.concatenate((im, _deblur_prompt(im)), -1)
        pred = np.clip(_run(m, in_im)[0].permute(1, 2, 0).numpy(), 0, 1)
        return (pred * 255).astype(np.uint8)[ph:, pw:]
    if tarea == "dewarp":
        N = 256
        small = cv2.resize(img, (N, N)) / 255.0
        base = np.tile(np.arange(N, dtype=np.float32).reshape(1, N), (N, 1))
        base_c = np.stack([base, base.T], -1) / N
        prompt = np.concatenate([base_c, np.ones((N, N, 1), np.float32)], -1)   # máscara = toda la página
        in_im = np.concatenate([small, prompt], -1)
        t = torch.from_numpy(in_im.transpose(2, 0, 1)).unsqueeze(0).float()
        with torch.no_grad():
            pred = m(t)[0][:2].permute(1, 2, 0).numpy() + base_c
        for _ in range(15):
            pred = cv2.blur(pred, (3, 3), borderType=cv2.BORDER_REPLICATE)
        pred = (cv2.resize(pred, (w, h)) * (w, h)).astype(np.float32)
        return cv2.remap(img, pred[:, :, 0], pred[:, :, 1], cv2.INTER_LINEAR)
    raise ValueError(tarea)


if __name__ == "__main__":
    ruta, tarea, salida = sys.argv[1:4]
    m = cargar_modelo()
    im = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    t0 = time.perf_counter()
    out = restaurar(m, im, tarea)
    print(tarea, im.shape, f"{time.perf_counter()-t0:.1f}s")
    cv2.imencode(".png", out)[1].tofile(salida)
