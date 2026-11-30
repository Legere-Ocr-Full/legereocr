"""Reglas de partición de lotes del dominio es-legal (ver docs/DISENO.md): títulos que abren un documento.

``REGLAS_LOTE``: lista de reglas ``{"nombre", "patron", "peso", "donde"}``. ``donde``: ``"inicio"`` (primeras
líneas de la página nueva, por omisión) o ``"fin_anterior"`` (últimas líneas de la página previa). El peso se suma
a los log-odds del corte; ``legereocr.segmentacion`` las lee sin que el núcleo conozca ninguna palabra.
"""

_TITULOS = (r"acta|certificado|certificaci[oó]n|constancia|contrato|resoluci[oó]n|oficio|circular|memorando|"
            r"informe|factura|cuenta de cobro|poder|sentencia|auto|memorial|estudio previo|orden de servicio|"
            r"comprobante|paz y salvo|escritura")

REGLAS_LOTE = [
    {"nombre": "titulo_de_documento", "donde": "inicio", "peso": 1.4,
     "patron": r"^\s*(?:" + _TITULOS + r")\b.{0,60}$"},
    {"nombre": "cierre_de_documento", "donde": "fin_anterior", "peso": 0.8,
     "patron": r"\b(?:atentamente|cordialmente|firma autorizada|fin del documento|se firma en)\b"},
]
