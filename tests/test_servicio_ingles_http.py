"""Las pruebas del servicio HTTP (``test_servicio.py``), SIN modificarlas, recorridas por las rutas, los
parámetros y los campos de lote en INGLÉS (``/v1/jobs?kind=ocr``, ``/v1/sync/``, ``/v1/batches``, ``/health``,
``/metrics``). Un alias no puede saltarse un límite (cuerpo, tipo de contenido, Host, token, tasa,
contrapresión, entrada hostil): son las mismas aserciones sobre el mismo manejador. Ver
``tests/servicio_ingles.py`` para la reescritura de rutas."""

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from tests.servicio_ingles import rutas_en_ingles  # noqa: E402,F401  (fixture autouse)
from tests.test_servicio import (  # noqa: E402,F401
    real, srv,
    test_cabeceras_seguras_y_404_json,
    test_cancelar_en_curso_y_en_cola,
    test_caida_del_trabajador_no_tumba_el_servicio,
    test_contrapresion_429_exacta_con_clientes_simultaneos,
    test_cuerpo_demasiado_grande_413_declarado_y_en_streaming,
    test_errores_sin_trazas_ni_rutas_internas,
    test_formatos_y_tipos_de_contenido_rechazados,
    test_hostil_bomba_pdf_roto_cifrado_y_paginas,
    test_hostil_bomba_por_la_via_asincrona,
    test_host_ajeno_rechazado_dns_rebinding,
    test_lote_con_base64,
    test_n_clientes_simultaneos_no_mezclan_resultados,
    test_plazo_agotado_mata_el_proceso_y_el_siguiente_funciona,
    test_token_y_limite_de_tasa,
    test_trabajo_asincrono_ciclo_completo,
)
