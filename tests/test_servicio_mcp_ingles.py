"""``test_servicio_mcp.py`` con las herramientas (``locate``) y los argumentos (``path``, ``pages``, ``value``,
``threshold``) en inglés, sin modificar las pruebas originales."""

import pytest

from tests.servicio_ingles import rutas_en_ingles  # noqa: F401  (fixture autouse)
from tests.test_servicio_mcp import (  # noqa: F401
    servidor,
    test_bucle_stdio_errores_de_transporte,
    test_herramienta_ocr_y_rutas,
    test_protocolo_basico,
)
