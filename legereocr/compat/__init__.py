"""Adaptadores de compatibilidad con APIs ajenas.

Cada módulo de este paquete imita la superficie pública de otra librería de OCR
para que un proyecto consumidor migre a Legere cambiando UNA importación:

* ``legereocr.compat.paddle`` — clase ``PaddleOCR`` espejo de PaddleOCR 3.x
  (``predict``/``ocr``, resultados dict con ``rec_texts``/``rec_scores``/
  ``rec_boxes`` + indexado clásico ``[caja, (texto, conf)]``).

Los adaptadores NO añaden dependencias: traducen kwargs y formas de resultado
sobre el motor ``legereocr.Legere`` ya existente.
"""

__all__ = ["paddle"]
