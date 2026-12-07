"""Mejora de imagen sin OCR (producto 2): deskew + recetas del diagnóstico.

Usa ``ingesta`` y ``pre``. No exige modelos ONNX, pero si están, los jueces de
``pre.recetas`` (color legible, desenfoque) cargan un detector y un
reconocedor la primera vez que su compuerta dispara; quedan en una caché del
proceso (``recetas._juez_motores``, una por carpeta) que ``Legere.cerrar()``
no suelta. Sin modelos, cada juez cae a su regla sin OCR.
No corrige la orientación 90/180/270 (eso exige el clasificador de
``motores.orientacion``): solo endereza el sesgo fino y aplica las recetas que
el diagnóstico pida. Una página limpia sale INTACTA (mismos píxeles).
"""

from __future__ import annotations

import os
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from legereocr import ingesta, pre

__all__ = ["PaginaMejorada", "iterar_mejoradas", "mejorar", "escribir_mejoradas"]

_PUNTOS_POR_DEFECTO = (595.0, 842.0)   # A4, si la ingesta no trae tamaño físico
_BANDERAS = ("ruidosa", "iluminacion_desigual", "bajo_contraste", "oscura",
             "lavada", "borrosa")


@dataclass
class PaginaMejorada:
    """Una página corregida: imagen BGR/gris, índice 0-based y qué se le aplicó."""

    indice: int
    imagen: np.ndarray
    ancho_pt: float
    alto_pt: float
    diagnostico: dict
    aplicado: list[str]       # recetas activadas (["deskew", "clahe", ...]); [] = intacta

    @property
    def intacta(self) -> bool:
        return not self.aplicado


def iterar_mejoradas(ruta: str | Path, paginas: slice | None = None,
                     password: str | None = None) -> Iterator[PaginaMejorada]:
    """Mejora cada página de ``ruta`` (PDF o imagen) en streaming.

    La primera vez baja a la caché los modelos de los jueces y UVDoc (``LEGERE_DESCARGA=0`` lo apaga).
    """
    from legereocr.motores.descarga import asegurar_para_mejora
    asegurar_para_mejora()
    for cruda in ingesta.iterar_paginas(ruta, paginas=paginas, password=password):
        try:
            imagen = cruda.imagen
            alto_in, ancho_in = imagen.shape[:2]
            diag = pre.diagnosticar(imagen)
            datos_vista: dict = {}
            corregida, transformacion = pre.corregir(imagen, diag, vista=datos_vista)
            if datos_vista:
                # color_legible: lo que se muestra conserva el color del original; foto con mesa: la corrección fotométrica solo
                # dentro del papel (``pre.vista``; sin OCR, papel = región central)
                from legereocr.pre.vista import vista_de
                corregida = vista_de(corregida, datos_vista)
            elif transformacion.deskew_grados and not diag.get("foto_correccion"):
                from legereocr.pre.geometria import rellenar_cunas
                corregida = rellenar_cunas(corregida, transformacion.deskew_grados)
        finally:
            cruda.liberar_imagen()
        aplicado = []
        if transformacion.deskew_grados:
            aplicado.append("deskew")
        aplicado += [b for b in _BANDERAS if diag.get(b)]
        if corregida is imagen or np.array_equal(corregida, imagen):
            aplicado = []
        ancho_pt, alto_pt = float(cruda.ancho_pt or 0.0), float(cruda.alto_pt or 0.0)
        if corregida.shape[:2] != (alto_in, ancho_in):
            # el deskew agranda el lienzo y la ampliación cambia los px, no el papel: el tamaño físico sigue a la imagen
            # (si no, el PDF de salida estira la página inclinada a las proporciones de la original)
            escala = float(transformacion.escala) if transformacion.escala and transformacion.escala > 0 else 1.0
            ancho_pt *= corregida.shape[1] / (ancho_in * escala)
            alto_pt *= corregida.shape[0] / (alto_in * escala)
        yield PaginaMejorada(
            indice=cruda.indice, imagen=corregida,
            ancho_pt=ancho_pt, alto_pt=alto_pt,
            diagnostico=diag, aplicado=aplicado)


def mejorar(ruta: str | Path, salida: str | Path | None = None,
            paginas: slice | None = None, password: str | None = None,
            ) -> list[PaginaMejorada]:
    """Mejora el documento; con ``salida`` lo escribe (PDF o imagen) y devuelve las páginas."""
    if salida is None:
        return list(iterar_mejoradas(ruta, paginas=paginas, password=password))
    resultado: list[PaginaMejorada] = []

    def flujo():
        for pagina in iterar_mejoradas(ruta, paginas=paginas, password=password):
            resultado.append(pagina)
            yield pagina

    escribir_mejoradas(flujo(), salida, origen=ruta)
    return resultado


def escribir_mejoradas(paginas: Iterator[PaginaMejorada], salida: str | Path, *,
                       origen: str | Path | None = None) -> list[Path]:
    """Escribe el flujo: ``.pdf`` → un PDF (solo imagen); otro → imagen (una por página).

    Con varias páginas y salida de imagen se numera ``nombre-001.ext``. Los
    PNG/TIFF/BMP son sin pérdida; JPEG recomprime (usar PNG o PDF para
    conservar la página limpia bit a bit). Con ``origen``, ningún destino
    (tampoco los numerados) puede ser ese archivo: ``ValueError`` antes de pisarlo.
    """
    salida = Path(salida)
    if salida.suffix.lower() == ".pdf":
        _exigir_no_es_origen(salida, origen)
        return [_escribir_pdf(paginas, salida)]
    escritas: list[Path] = []
    pendiente: PaginaMejorada | None = None
    for pagina in paginas:
        if pendiente is not None:
            if not escritas:
                escritas.append(_escribir_imagen(pendiente.imagen,
                                                 _numerada(salida, pendiente.indice), origen))
            escritas.append(_escribir_imagen(pagina.imagen,
                                             _numerada(salida, pagina.indice), origen))
        pendiente = pendiente or pagina
    if pendiente is not None and not escritas:
        escritas.append(_escribir_imagen(pendiente.imagen, salida, origen))
    return escritas


def _numerada(salida: Path, indice: int) -> Path:
    return salida.with_name(f"{salida.stem}-{indice + 1:03d}{salida.suffix}")


def _exigir_no_es_origen(destino: Path, origen: str | Path | None) -> None:
    """``ValueError`` si ``destino`` es el archivo de entrada (sin distinguir mayúsculas en Windows)."""
    if origen is None or not isinstance(origen, (str, os.PathLike)):
        return
    try:
        mismo = os.path.samefile(destino, origen)
    except OSError:  # el destino aún no existe: comparación léxica normalizada
        mismo = (os.path.normcase(os.path.abspath(destino))
                 == os.path.normcase(os.path.abspath(origen)))
    if mismo:
        raise ValueError(f"la salida '{destino}' es el documento de entrada; elige otra ruta")


def _escribir_imagen(imagen: np.ndarray, destino: Path,
                     origen: str | Path | None = None) -> Path:
    _exigir_no_es_origen(destino, origen)
    # imencode + tofile: cv2.imwrite falla con rutas unicode en Windows
    ok, datos = cv2.imencode(destino.suffix.lower() or ".png", imagen)
    if not ok:
        raise ValueError(f"formato de imagen no soportado para la salida: '{destino.suffix}'")
    datos.tofile(str(destino))
    return destino


def _escribir_pdf(paginas: Iterator[PaginaMejorada], destino: Path) -> Path:
    import pikepdf
    from pikepdf import Dictionary, Name

    pdf = pikepdf.Pdf.new()
    for pagina in paginas:
        img = np.ascontiguousarray(pagina.imagen)
        alto, ancho = img.shape[:2]
        if img.ndim == 3 and img.shape[2] == 3:
            img, espacio = cv2.cvtColor(img, cv2.COLOR_BGR2RGB), Name.DeviceRGB
        elif img.ndim == 3:
            img, espacio = img[:, :, 0], Name.DeviceGray
        else:
            espacio = Name.DeviceGray
        flujo = pdf.make_stream(zlib.compress(np.ascontiguousarray(img).tobytes(), 6))
        flujo.Type, flujo.Subtype = Name.XObject, Name.Image
        flujo.Width, flujo.Height = ancho, alto
        flujo.ColorSpace, flujo.BitsPerComponent = espacio, 8
        flujo.Filter = Name.FlateDecode
        w_pt = pagina.ancho_pt or _PUNTOS_POR_DEFECTO[0]
        h_pt = pagina.alto_pt or (w_pt * alto / ancho)
        contenido = pdf.make_stream(f"q {w_pt:.2f} 0 0 {h_pt:.2f} 0 0 cm /Im0 Do Q".encode())
        from legereocr.salidas._comun import pagina_en_blanco
        hoja = pagina_en_blanco(pdf, w_pt, h_pt)
        hoja.Resources = Dictionary(XObject=Dictionary(Im0=flujo))
        hoja.Contents = contenido
    if len(pdf.pages) == 0:
        raise ValueError("la selección de páginas no produjo ninguna página que escribir")
    pdf.save(str(destino))
    return destino
