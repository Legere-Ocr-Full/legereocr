"""Protocolo HTTP de uvicorn con plazo para recibir las cabeceras (defensa contra slowloris).

uvicorn (h11) no arma ningún temporizador al aceptar una conexión: una que manda media cabecera, o nada, vive
para siempre y ocupa un cupo de ``limit_concurrency``; con tantas como el tope, toda petición legítima recibe 503.
Aquí cada conexión debe EMPEZAR una petición (cabeceras completas) dentro de ``plazo_cabeceras`` segundos desde que
se abre y desde que termina cada respuesta; si no, se cierra. El cuerpo tiene su propio plazo (``plazo_subida``).
"""
from __future__ import annotations

from uvicorn.protocols.http.h11_impl import H11Protocol

__all__ = ["H11ConPlazo", "protocolo_con_plazo"]


class H11ConPlazo(H11Protocol):
    plazo_cabeceras: float = 10.0
    _plazo = None

    def connection_made(self, transport) -> None:
        super().connection_made(transport)
        self._armar()

    def on_response_complete(self) -> None:
        super().on_response_complete()
        self._armar()

    def connection_lost(self, exc) -> None:
        self._desarmar()
        super().connection_lost(exc)

    def _armar(self) -> None:
        self._desarmar()
        if self.plazo_cabeceras > 0 and not self.transport.is_closing():
            self._plazo = self.loop.call_later(self.plazo_cabeceras, self._vencido, self.cycle)

    def _desarmar(self) -> None:
        if self._plazo is not None:
            self._plazo.cancel()
            self._plazo = None

    def _vencido(self, ciclo) -> None:
        self._plazo = None
        # ninguna petición nueva empezó desde que se armó: cabeceras incompletas o conexión muda
        if self.cycle is ciclo and (ciclo is None or ciclo.response_complete):
            self.transport.close()


def protocolo_con_plazo(segundos: float) -> type:
    return type("H11ConPlazo", (H11ConPlazo,), {"plazo_cabeceras": float(segundos)})
