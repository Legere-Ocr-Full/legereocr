"""Consensos opt-in entre el reconocedor y una segunda lectura. Importar este paquete no carga nada pesado."""

from .vlm import ClienteVLM, ErrorVLM, InformeConsenso, aplicar_consenso, url_vlm

__all__ = ["ClienteVLM", "ErrorVLM", "InformeConsenso", "aplicar_consenso", "url_vlm"]
