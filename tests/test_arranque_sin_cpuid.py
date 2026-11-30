"""Arrancar no debe pagar el CPUID de py-cpuinfo (subproceso de ~2 s) si nadie lo lee."""
import logging

import pytest

from legereocr import hardware, perfiles


def _sin_cpuid(monkeypatch):
    def prohibido():
        raise AssertionError("se consultó py-cpuinfo en el arranque")
    monkeypatch.setattr(hardware, "_info_cpuid", prohibido)


def test_resolver_perfil_no_consulta_cpuid_sin_log_info(monkeypatch, caplog):
    _sin_cpuid(monkeypatch)
    monkeypatch.delenv("LEGERE_INT8", raising=False)
    hw = hardware._Hardware({"hilos_logicos": 8, "ram_disponible_mb": 16000, "vnni": False,
                             "nucleos_fisicos": 4, "avx2": True, "avx512": False}, pendiente=True)
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        perfil = perfiles.resolver_perfil("equilibrado", hw=hw)
    assert perfil.nombre == "equilibrado"
    assert hw._pendiente is True


def test_con_log_info_si_se_informa_vnni(monkeypatch, caplog):
    monkeypatch.delenv("LEGERE_INT8", raising=False)
    monkeypatch.setattr(hardware, "_info_cpuid", lambda: ("cpu", frozenset({"avx512_vnni"})))
    hw = hardware._Hardware({"hilos_logicos": 8, "ram_disponible_mb": 16000, "vnni": False,
                             "nucleos_fisicos": 4, "avx2": True, "avx512": False}, pendiente=True)
    with caplog.at_level(logging.INFO, logger="legereocr.perfiles"):
        perfiles.resolver_perfil("equilibrado", hw=hw)
    assert any("VNNI=si" in r.getMessage() for r in caplog.records)
