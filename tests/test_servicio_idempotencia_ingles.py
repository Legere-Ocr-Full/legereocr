"""La idempotencia por HTTP (``test_servicio_cola_idempotencia.py``) por las rutas en inglés, sin modificar las
pruebas: la misma ``Idempotency-Key`` devuelve el mismo trabajo y un cliente no ve el de otro."""

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from tests.servicio_ingles import rutas_en_ingles  # noqa: E402,F401  (fixture autouse)
from tests.test_servicio_cola_idempotencia import (  # noqa: E402,F401
    srv,
    test_http_cliente_b_no_obtiene_el_trabajo_de_a,
    test_http_lote_con_clave,
    test_http_reintento_misma_clave,
    test_http_reintentos_simultaneos_crean_un_trabajo,
)
