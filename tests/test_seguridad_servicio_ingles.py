"""``test_seguridad_servicio.py`` (HTTP crudo, lotes, MCP) recorrido, SIN modificarlo, por las rutas en inglés y
con las herramientas y argumentos MCP en inglés: el alias no puede abrir un hueco que el nombre español cierra.
Ver ``tests/servicio_ingles.py``."""

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from tests.servicio_ingles import rutas_en_ingles  # noqa: E402,F401  (fixture autouse)
from tests.test_seguridad_servicio import (  # noqa: E402,F401
    raiz, srv,
    test_content_length_y_transfer_encoding_a_la_vez_400_y_cierre,
    test_lotes_simultaneos_acotados_y_json_anidado_400,
    test_mcp_flujos_alternos_y_dispositivos_rechazados,
    test_mcp_mensajes_malformados_no_tumban_el_bucle,
    test_mcp_union_aparecida_entre_validar_y_abrir_no_se_atraviesa,
    test_mcp_union_hacia_unc_se_rechaza_sin_resolverla,
    test_trabajo_cancelado_vencido_o_fallido_no_deja_restos,
    test_trabajo_terminado_conserva_solo_su_resultado,
)
