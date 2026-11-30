"""Imágenes corregidas por página con la RAM acotada (transcrito y Word).

``Legere.pdf_transcrito`` y ``Legere.word`` necesitan la imagen corregida de cada página
DESPUÉS del OCR de todo el documento (figuras, tablas complejas, reglas). Guardarlas todas
en RAM crece ~22 MB por página carta a 300 dpi: un escaneo real de 428 páginas pasó de 8 GB
y el OCR de las últimas falló sin memoria. Hasta ``presupuesto_bytes`` quedan en RAM; las
siguientes van crudas (``.npy``) a un directorio temporal (``TMPDIR``) que ``cerrar()`` borra:
~22 MB de disco por página desbordada a cambio de ~20 ms por página (PNG sin pérdida
comprimía 2.4x pero costaba ~0.4 s por página escaneada, un tercio del OCR). Si el disco
falla (tmpfs lleno, sin escritura) se avisa una vez y se sigue en RAM, como antes del almacén.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np

_log = logging.getLogger("legereocr.almacen_imagenes")

# ~45 páginas carta a 300 dpi: un documento corto no toca el disco
PRESUPUESTO_RAM_BYTES = 1 << 30


class AlmacenImagenes:
    """``{indice_de_pagina: ndarray}`` con desborde a disco; se lee con ``get``."""

    def __init__(self, presupuesto_bytes: int | None = None) -> None:
        self._presupuesto = (PRESUPUESTO_RAM_BYTES if presupuesto_bytes is None
                             else presupuesto_bytes)
        self._en_ram: dict[int, np.ndarray] = {}
        self._en_disco: dict[int, tuple[Path, tuple]] = {}
        self._bytes_ram = 0
        self._dir: tempfile.TemporaryDirectory | None = None
        self._sin_disco = False

    def __setitem__(self, indice: int, imagen: np.ndarray) -> None:
        self._quitar(indice)
        if (self._bytes_ram + imagen.nbytes > self._presupuesto and not self._sin_disco
                and self._a_disco(indice, imagen)):
            return
        self._en_ram[indice] = imagen
        self._bytes_ram += imagen.nbytes

    def _a_disco(self, indice: int, imagen: np.ndarray) -> bool:
        ruta = None
        try:
            if self._dir is None:
                self._dir = tempfile.TemporaryDirectory(prefix="legere-imagenes-")
            ruta = Path(self._dir.name) / f"{indice}.npy"
            np.save(ruta, np.asarray(imagen), allow_pickle=False)
        except OSError as exc:
            if ruta is not None:
                ruta.unlink(missing_ok=True)
            self._sin_disco = True
            _log.warning("sin espacio para desbordar imágenes de página a disco (%s); siguen "
                         "en RAM. Apunte TMPDIR a un volumen con espacio", exc)
            return False
        # ImagenNativa lleva las reglas vectoriales de la página: se reponen al leer
        self._en_disco[indice] = (ruta, tuple(getattr(imagen, "reglas_px", ()) or ()))
        return True

    def get(self, indice: int, defecto=None):
        if indice in self._en_ram:
            return self._en_ram[indice]
        guardada = self._en_disco.get(indice)
        if guardada is None:
            return defecto
        ruta, reglas = guardada
        imagen = np.load(ruta, allow_pickle=False)
        if reglas:
            from legereocr.ingesta.pdf import ImagenNativa
            imagen = imagen.view(ImagenNativa)
            imagen.reglas_px = reglas
        return imagen

    def __getitem__(self, indice: int) -> np.ndarray:
        imagen = self.get(indice)
        if imagen is None:
            raise KeyError(indice)
        return imagen

    def __contains__(self, indice: object) -> bool:
        return indice in self._en_ram or indice in self._en_disco

    def __len__(self) -> int:
        return len(self._en_ram) + len(self._en_disco)

    def en_disco(self) -> int:
        """Cuántas páginas desbordaron a disco (diagnóstico)."""
        return len(self._en_disco)

    def _quitar(self, indice: int) -> None:
        anterior = self._en_ram.pop(indice, None)
        if anterior is not None:
            self._bytes_ram -= anterior.nbytes
        guardada = self._en_disco.pop(indice, None)
        if guardada is not None:
            guardada[0].unlink(missing_ok=True)

    def cerrar(self) -> None:
        self._en_ram.clear()
        self._en_disco.clear()
        self._bytes_ram = 0
        if self._dir is not None:
            self._dir.cleanup()
            self._dir = None

    def __enter__(self) -> AlmacenImagenes:
        return self

    def __exit__(self, *exc) -> None:
        self.cerrar()
