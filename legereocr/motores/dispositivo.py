"""Dispositivo de cómputo de las sesiones ONNX: CPU (por defecto) o GPU opcional.

``Perfil.dispositivo`` / ``LEGERE_DISPOSITIVO``:

* ``cpu``     — siempre CPU (el camino de siempre: caché de grafo, OpenVINO si está).
* ``cuda``    — ``CUDAExecutionProvider`` (extra ``gpu``, tarjetas NVIDIA).
* ``directml``— ``DmlExecutionProvider`` (extra ``gpu`` en Windows; cualquier GPU DX12).
* ``auto``    — el primero disponible de cuda > directml; si no hay ninguno, CPU. Con el
  ``onnxruntime`` de CPU común (lo que instala el paquete base) no hay proveedor de GPU, así
  que ``auto`` es CPU y nada cambia: la GPU solo entra si el usuario instaló su variante de ORT.

Es una variable ORTOGONAL a ``LEGERE_MOTOR`` (``auto|ort|openvino``): el motor elige el
runtime de CPU; el dispositivo, el hardware. Con GPU efectiva se omite OpenVINO y el caché
de grafos optimizados (son de CPU: el grafo serializado lleva transformaciones propias de la
CPU de la máquina).

Respaldo: una GPU pedida (o detectada) que no esté, o cuya sesión no se pueda crear, cae a
CPU con un aviso claro (una vez por motivo). Los proveedores van siempre seguidos de
``CPUExecutionProvider`` para los nodos que la GPU no soporte; el log INFO dice qué proveedor
quedó realmente al frente.
"""

from __future__ import annotations

import logging
import threading

_log = logging.getLogger("legereocr.motores.dispositivo")

PROVEEDORES = {
    "cuda": "CUDAExecutionProvider",
    "directml": "DmlExecutionProvider",
}
VALIDOS = ("auto", "cpu", "cuda", "directml")
PROVEEDOR_CPU = "CPUExecutionProvider"

_candado = threading.Lock()
_avisados: set[str] = set()
_inutilizables: set[str] = set()


def _avisar_una_vez(clave: str, mensaje: str, *args) -> None:
    with _candado:
        if clave in _avisados:
            return
        _avisados.add(clave)
    _log.warning(mensaje, *args)


def proveedores_ort() -> list[str]:
    """Proveedores que la instalación actual de onnxruntime ofrece (lista vacía si falla)."""
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:  # sin onnxruntime importable: el error real saldrá al crear la sesión
        return []


def resolver_dispositivo(pedido: str | None) -> tuple[str, list[str]]:
    """``(dispositivo efectivo, proveedores ORT)`` para el valor pedido.

    El dispositivo efectivo es ``"cpu"``, ``"cuda"`` o ``"directml"``. Con GPU los proveedores
    son ``[gpu, CPU]``; con CPU, ``[CPU]``. Nunca lanza: un valor desconocido se trata como
    ``auto`` y una GPU no disponible cae a CPU (con aviso).
    """
    valor = str(pedido or "auto").strip().lower()
    if valor not in VALIDOS:
        _avisar_una_vez(f"valor:{valor}", "dispositivo %r desconocido (válidos: %s): se usa auto",
                        valor, ", ".join(VALIDOS))
        valor = "auto"
    if valor == "cpu":
        return "cpu", [PROVEEDOR_CPU]
    disponibles = proveedores_ort()
    if valor == "auto":
        for nombre in ("cuda", "directml"):
            if PROVEEDORES[nombre] in disponibles and nombre not in _inutilizables:
                return nombre, [PROVEEDORES[nombre], PROVEEDOR_CPU]
        return "cpu", [PROVEEDOR_CPU]
    if valor in _inutilizables:           # ya falló en este proceso: no se reintenta por sesión
        return "cpu", [PROVEEDOR_CPU]
    if PROVEEDORES[valor] not in disponibles:
        _avisar_una_vez(
            f"ausente:{valor}",
            "dispositivo=%s pedido pero onnxruntime no ofrece %s (proveedores: %s): se usa CPU. "
            "Para GPU instale (extra gpu): pip uninstall onnxruntime && pip install onnxruntime-directml (Windows) u onnxruntime-gpu (otros SO)",
            valor, PROVEEDORES[valor], ", ".join(disponibles) or "ninguno")
        return "cpu", [PROVEEDOR_CPU]
    return valor, [PROVEEDORES[valor], PROVEEDOR_CPU]


def avisar_respaldo(dispositivo: str, motivo: str) -> None:
    """Deja constancia (una vez) de que una sesión de GPU cayó a CPU y no la reintenta en este proceso.

    Caso típico: el proveedor está instalado pero no hay dispositivo utilizable (en una máquina de
    desarrollo, DirectML responde «No devices detected» y ORT deja la CPU); reintentarlo en cada
    sesión solo repetiría el ruido y el doble trabajo de crear la sesión.
    """
    with _candado:
        _inutilizables.add(dispositivo)
    _avisar_una_vez(f"respaldo:{dispositivo}:{motivo}",
                    "GPU (%s) no utilizable (%s): la sesión se crea en CPU", dispositivo, motivo)


def describir(pedido: str | None) -> str:
    """Resumen para ``legere info``: pedido, efectivo y proveedores disponibles."""
    efectivo, _ = resolver_dispositivo(pedido)
    disponibles = ", ".join(proveedores_ort()) or "ninguno"
    return f"{efectivo} (pedido: {pedido or 'auto'}; proveedores ORT: {disponibles})"
