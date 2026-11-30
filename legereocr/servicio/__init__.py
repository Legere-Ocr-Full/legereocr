"""LegereOCR como servicio: HTTP con cola acotada (extra ``[servicio]``) y servidor MCP por stdio.

``import legereocr`` no importa este paquete. ``config``, ``cola`` y ``trabajador`` solo usan la
biblioteca estándar (el servidor MCP no necesita el extra); ``app`` necesita Starlette y uvicorn.

- ``python -m legereocr.servicio`` (o ``legere-servicio``): servicio HTTP, por defecto en 127.0.0.1:8765.
- ``python -m legereocr.servicio.mcp_stdio --raiz CARPETA`` (o ``legere-mcp``): servidor MCP.
"""

from legereocr.servicio.config import ConfigError, Configuracion

__all__ = ["ConfigError", "Configuracion"]
