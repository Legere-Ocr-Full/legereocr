"""Tests de hardware.py (detección real), perfiles.py (hw simulados) y paralelo.py (pool)."""

from __future__ import annotations

import logging
import os
import random
import threading
import time

import pytest

from legereocr import hardware, paralelo
from legereocr.hardware import detectar_hardware, ram_disponible_mb
from legereocr.paralelo import PoolPaginas
from legereocr.perfiles import Perfil, resolver_perfil

# Hardware simulado de las dos máquinas de referencia del diseño (docs/DISENO.md).
HW_LAPTOP = {
    "hilos_logicos": 12, "nucleos_fisicos": 6,
    "ram_total_mb": 7400, "ram_disponible_mb": 4500,
    "avx2": True, "avx512": False, "vnni": False,
    "nombre_cpu": "AMD Ryzen 5 5600H", "metodo_nucleos": "simulado",
}
HW_SERVIDOR = {
    "hilos_logicos": 24, "nucleos_fisicos": 12,
    "ram_total_mb": 65536, "ram_disponible_mb": 58000,
    "avx2": True, "avx512": True, "vnni": True,
    "nombre_cpu": "AMD Ryzen 9 9900X", "metodo_nucleos": "simulado",
}
HW_ESCASO = dict(HW_LAPTOP, ram_total_mb=4096, ram_disponible_mb=3000)


@pytest.fixture(autouse=True)
def _sin_overrides_de_entorno(monkeypatch):
    """Aísla los tests de LEGERE_* que pudiera tener la sesión del desarrollador."""
    for variable in ("LEGERE_WORKERS", "LEGERE_INTRA", "LEGERE_BATCH",
                     "LEGERE_DET_LADO", "LEGERE_INT8"):
        monkeypatch.delenv(variable, raising=False)


# ---------------------------------------------------------------------------
# detectar_hardware — en la máquina real
# ---------------------------------------------------------------------------

def test_detectar_hardware_claves_y_plausibilidad():
    hw = detectar_hardware()
    esperadas = {"hilos_logicos", "nucleos_fisicos", "ram_total_mb", "ram_disponible_mb",
                 "avx2", "avx512", "vnni", "nombre_cpu", "metodo_nucleos"}
    assert esperadas <= set(hw)
    assert hw["hilos_logicos"] == os.cpu_count()
    assert 1 <= hw["nucleos_fisicos"] <= hw["hilos_logicos"]
    assert hw["ram_total_mb"] > 1000          # cualquier máquina real de este siglo
    assert 0 < hw["ram_disponible_mb"] <= hw["ram_total_mb"]
    for capacidad in ("avx2", "avx512", "vnni"):
        assert isinstance(hw[capacidad], bool)
    assert isinstance(hw["nombre_cpu"], str) and hw["nombre_cpu"]
    # VNNI sin AVX2 no existe en x86: coherencia interna de los flags.
    if hw["vnni"]:
        assert hw["avx2"]


@pytest.mark.skipif(os.name != "nt", reason="API de núcleos solo en Windows")
def test_nucleos_fisicos_por_api_windows():
    assert detectar_hardware()["metodo_nucleos"] == "api_windows"


def test_ram_disponible_mb_suelta_y_coherente():
    hw = detectar_hardware()
    medida = ram_disponible_mb()
    assert isinstance(medida, int) and medida > 100
    # Misma fuente que el dict: deben parecerse (margen amplio: la RAM fluctúa).
    assert abs(medida - hw["ram_disponible_mb"]) < 2048


def test_ram_disponible_mb_es_barata():
    ram_disponible_mb()  # primera llamada fuera de la medición
    inicio = time.perf_counter()
    for _ in range(50):
        ram_disponible_mb()
    assert time.perf_counter() - inicio < 0.5  # sonda apta para bucle de backpressure


# ---------------------------------------------------------------------------
# resolver_perfil — hw simulados de la tabla de perfiles
# ---------------------------------------------------------------------------

def test_auto_en_laptop_da_equilibrado():
    perfil = resolver_perfil("auto", HW_LAPTOP)
    assert perfil.nombre == "equilibrado"
    assert perfil.det_modelo == "det_v6_tiny"
    assert perfil.rec_modelo == "rec_latin"
    assert perfil.workers == 3          # min(3, 6 fisicos // 2)
    assert perfil.intra_op == 3
    assert perfil.rec_batch == 8
    assert perfil.arena is False        # arena apagado por defecto
    assert perfil.det_limite_lado == 960
    assert perfil.tiling is False
    assert perfil.spinning is False     # spinning OFF fuera del servidor
    assert perfil.int8 is False
    assert perfil.umbral_confianza == 0.5


def test_auto_en_servidor_da_equilibrado(tmp_path):
    # oct-2026: con det_v6_tiny, equilibrado iguala la calidad de maximo a 1.8x la
    # velocidad y ~1/4 de la RAM (benchmark/catalogo/VALIDACION-DET-V6-TINY.md).
    perfil = resolver_perfil("auto", HW_SERVIDOR, modelos_dir=tmp_path)
    assert perfil.nombre == "equilibrado"
    assert perfil.det_modelo == "det_v6_tiny"
    assert (perfil.workers, perfil.intra_op, perfil.rec_batch) == (3, 3, 8)
    assert perfil.det_limite_lado == 960 and perfil.tiling is False
    assert perfil.int8 is False


def test_maximo_pedido_en_servidor(tmp_path):
    # modelos_dir vacío: con VNNI pero SIN artefactos *_int8.onnx el perfil
    # queda en FP32 (la activación con artefactos se cubre en test_int8.py).
    perfil = resolver_perfil("maximo", HW_SERVIDOR, modelos_dir=tmp_path)
    assert perfil.nombre == "maximo"
    assert perfil.det_modelo == "det_v6_tiny"
    assert perfil.rec_modelo == "rec_latin"
    assert perfil.workers == 3
    assert perfil.intra_op == 8         # 3 x 8 = 24 hilos: medido 2.53 vs 2.83 s/pág y 3.4 vs 7.3 GB
    assert perfil.rec_batch == 24
    assert perfil.arena is False        # el arena se activa con LEGERE_ARENA=1
    assert perfil.det_limite_lado == 1600
    assert perfil.tiling is True
    assert perfil.spinning is False     # medido: sin ganancia y compite con los otros procesos del equipo
    assert perfil.int8 is False         # sin artefactos INT8 no hay activación
    assert perfil.rec_int8 is None and perfil.det_int8 is None


def test_auto_con_ram_escasa_da_minimo():
    perfil = resolver_perfil("auto", HW_ESCASO)
    assert perfil.nombre == "minimo"
    assert perfil.det_modelo == "det_v6_tiny"
    assert 1 <= perfil.workers <= 2
    assert perfil.intra_op == 2
    assert perfil.rec_batch == 6
    assert perfil.det_limite_lado == 960
    assert perfil.arena is False
    assert perfil.spinning is False


def test_auto_servidor_con_pocos_nucleos_no_da_maximo():
    hw = dict(HW_SERVIDOR, nucleos_fisicos=8, hilos_logicos=16)
    assert resolver_perfil("auto", hw).nombre == "equilibrado"


def test_auto_no_depende_de_la_ram_libre_del_momento(tmp_path):
    """H01: el servidor con casi toda la RAM ocupada sigue dando el mismo perfil y detector;
    la RAM libre solo recorta workers y arena."""
    holgado = resolver_perfil("auto", HW_SERVIDOR, modelos_dir=tmp_path)
    for libre in (58000, 9900, 3800, 500):
        hw = dict(HW_SERVIDOR, ram_disponible_mb=libre)
        p = resolver_perfil("auto", hw, modelos_dir=tmp_path)
        assert p.nombre == "equilibrado" and p.det_modelo == "det_v6_tiny"
        assert p.det_limite_lado == holgado.det_limite_lado
        assert p.rec_batch == holgado.rec_batch
    ocupado = resolver_perfil("auto", dict(HW_SERVIDOR, ram_disponible_mb=3800),
                              modelos_dir=tmp_path)
    assert ocupado.arena is False and ocupado.workers == 2
    medio = resolver_perfil("auto", dict(HW_SERVIDOR, ram_disponible_mb=9900),
                            modelos_dir=tmp_path)
    assert medio.arena is False and medio.workers == holgado.workers


def test_auto_laptop_con_poca_libre_no_baja_a_minimo():
    hw = dict(HW_LAPTOP, ram_disponible_mb=1500)
    p = resolver_perfil("auto", hw)
    assert p.nombre == "equilibrado" and p.workers <= 2


def test_perfil_manual_respeta_regla_de_oro():
    """maximo forzado en la laptop: workers × intra_op no excede los 12 hilos."""
    perfil = resolver_perfil("maximo", HW_LAPTOP)
    assert perfil.det_limite_lado == 1600        # el nombre manual manda en la tabla
    assert perfil.workers * perfil.intra_op <= HW_LAPTOP["hilos_logicos"]
    assert perfil.workers == 1                   # 12 hilos // 8 intra


def test_maquina_de_dos_hilos_no_sobre_suscribe():
    hw = dict(HW_LAPTOP, hilos_logicos=2, nucleos_fisicos=2)
    perfil = resolver_perfil("equilibrado", hw)
    assert perfil.workers * perfil.intra_op <= 2


def test_nombre_invalido():
    with pytest.raises(ValueError, match="Perfil desconocido"):
        resolver_perfil("turbo", HW_LAPTOP)


def test_overrides_de_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_WORKERS", "5")
    monkeypatch.setenv("LEGERE_INTRA", "2")
    monkeypatch.setenv("LEGERE_BATCH", "16")
    monkeypatch.setenv("LEGERE_DET_LADO", "1280")
    perfil = resolver_perfil("auto", HW_LAPTOP)
    assert (perfil.workers, perfil.intra_op) == (5, 2)
    assert perfil.rec_batch == 16
    assert perfil.det_limite_lado == 1280


def test_det_dpi_cero_por_entorno_fija_el_lado(monkeypatch):
    """LEGERE_DET_DPI=0 equivale a det_dpi_min=0 (sin adaptación); otros enteros siguen >= 1."""
    monkeypatch.setenv("LEGERE_DET_DPI", "0")
    monkeypatch.setenv("LEGERE_WORKERS", "0")
    perfil = resolver_perfil("auto", HW_LAPTOP)
    assert perfil.det_dpi_min == 0
    assert perfil.workers == 3                    # workers=0 sigue ignorado


def test_override_invalido_se_ignora_con_aviso(monkeypatch, caplog):
    monkeypatch.setenv("LEGERE_WORKERS", "muchos")
    monkeypatch.setenv("LEGERE_BATCH", "0")
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        perfil = resolver_perfil("auto", HW_LAPTOP)
    assert perfil.workers == 3 and perfil.rec_batch == 8   # tabla intacta
    avisos = [r.message for r in caplog.records if "ignorada" in r.message]
    assert len(avisos) == 2


def test_override_det_modelo(monkeypatch):
    """LEGERE_DET_MODELO pisa el detector del perfil (det_mobile en maximo)."""
    base = resolver_perfil("maximo", HW_SERVIDOR)
    assert base.det_modelo == "det_v6_tiny"         # default de maximo
    monkeypatch.setenv("LEGERE_DET_MODELO", "det_mobile")
    perfil = resolver_perfil("maximo", HW_SERVIDOR)
    assert perfil.det_modelo == "det_mobile"
    monkeypatch.setenv("LEGERE_DET_MODELO", "det_v6_medium")   # opt-in, no default
    assert resolver_perfil("maximo", HW_SERVIDOR).det_modelo == "det_v6_medium"


def test_override_det_modelo_invalido_se_ignora(monkeypatch, caplog):
    """Un detector desconocido se ignora con aviso; el perfil conserva el suyo."""
    monkeypatch.setenv("LEGERE_DET_MODELO", "det_inventado")
    with caplog.at_level(logging.WARNING, logger="legereocr.perfiles"):
        perfil = resolver_perfil("maximo", HW_SERVIDOR)
    assert perfil.det_modelo == "det_v6_tiny"       # tabla intacta
    assert any("LEGERE_DET_MODELO" in r.message and "ignorada" in r.message
               for r in caplog.records)


def test_log_legible_de_resolucion(caplog):
    with caplog.at_level(logging.INFO, logger="legereocr.perfiles"):
        resolver_perfil("auto", HW_SERVIDOR)
    linea = next(r.message for r in caplog.records if "workers" in r.message)
    assert "24 hilos" in linea and "58000MB libres" in linea
    assert "VNNI=si" in linea and "det_v6_tiny+rec_latin" in linea
    assert "3 workers x 3 hilos" in linea


def test_resolver_con_hardware_real_no_revienta():
    perfil = resolver_perfil("auto")    # hw=None → detección real
    assert isinstance(perfil, Perfil)
    assert perfil.workers >= 1 and perfil.intra_op >= 1
    assert perfil.det_modelo == "det_v6_tiny"
    assert perfil.rec_modelo == "rec_latin"


# ---------------------------------------------------------------------------
# PoolPaginas — orden, concurrencia acotada, excepciones y backpressure
# ---------------------------------------------------------------------------

def test_mapear_conserva_orden_con_duraciones_aleatorias():
    rng = random.Random(42)
    duraciones = [rng.uniform(0, 0.03) for _ in range(20)]

    def trabajo(i):
        time.sleep(duraciones[i])
        return i * 10

    resultados = list(PoolPaginas(workers=4).mapear(range(20), trabajo))
    assert resultados == [i * 10 for i in range(20)]


def test_mapear_limita_trabajos_en_vuelo():
    activos, maximo = 0, 0
    candado = threading.Lock()

    def trabajo(i):
        nonlocal activos, maximo
        with candado:
            activos += 1
            maximo = max(maximo, activos)
        time.sleep(0.02)
        with candado:
            activos -= 1
        return i

    list(PoolPaginas(workers=3).mapear(range(12), trabajo))
    assert maximo <= 3


def test_excepcion_por_item_no_mata_el_pool():
    def trabajo(i):
        if i in (2, 5):
            raise ValueError(f"pagina {i} rota")
        return i

    resultados = list(PoolPaginas(workers=3).mapear(range(8), trabajo))
    assert len(resultados) == 8
    for i, resultado in enumerate(resultados):
        if i in (2, 5):
            assert isinstance(resultado, ValueError)
            assert f"pagina {i} rota" in str(resultado)
        else:
            assert resultado == i


def test_entrada_perezosa_no_se_agota_de_golpe():
    """El iterable de entrada solo se consume cuando hay hueco en la ventana."""
    consumidos = []

    def fuente():
        for i in range(10):
            consumidos.append(i)
            yield i

    iterador = PoolPaginas(workers=2).mapear(fuente(), lambda x: x)
    next(iterador)
    assert len(consumidos) <= 4  # ventana (2) + reposición tras el primer yield


def test_workers_invalidos():
    with pytest.raises(ValueError):
        PoolPaginas(workers=0)


def test_backpressure_espera_y_se_recupera(monkeypatch, caplog):
    lecturas = iter([200, 200, 8000])  # dos sondeos bajos, luego RAM recuperada
    monkeypatch.setattr(hardware, "ram_disponible_mb", lambda: next(lecturas, 8000))

    pool = PoolPaginas(workers=2, ram_minima_mb=1200,
                       espera_ram_max_s=5.0, intervalo_sondeo_s=0.01)
    with caplog.at_level(logging.INFO, logger="legereocr.paralelo"):
        resultados = list(pool.mapear(range(4), lambda x: x + 1))
    assert resultados == [1, 2, 3, 4]
    mensajes = [r.message for r in caplog.records]
    assert any("se espera" in m for m in mensajes)
    assert any("recuperada" in m for m in mensajes)


def test_backpressure_con_timeout_no_se_cuelga(monkeypatch, caplog):
    monkeypatch.setattr(hardware, "ram_disponible_mb", lambda: 100)  # siempre baja

    pool = PoolPaginas(workers=2, ram_minima_mb=1200,
                       espera_ram_max_s=0.05, intervalo_sondeo_s=0.01)
    inicio = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="legereocr.paralelo"):
        resultados = list(pool.mapear(range(3), lambda x: x * 2))
    assert resultados == [0, 2, 4]                  # retrasa, jamás descarta
    assert time.monotonic() - inicio < 5.0          # no hay deadlock
    assert any("se continúa" in r.message for r in caplog.records)


def test_abandono_temprano_del_iterador():
    """Romper la iteración a medias no deja el pool colgado ni lanza nada raro."""
    procesados = []

    def trabajo(i):
        procesados.append(i)
        time.sleep(0.01)
        return i

    iterador = PoolPaginas(workers=2).mapear(range(50), trabajo)
    primeros = [next(iterador) for _ in range(3)]
    assert primeros == [0, 1, 2]
    iterador.close()                                # dispara el shutdown del finally
    assert len(procesados) < 50                     # no se procesó todo el iterable


# ---------------------------------------------------------------------------
# VNNI perezoso: el arranque normal no paga el CPUID de py-cpuinfo (~1.8 s)
# ---------------------------------------------------------------------------

def test_detectar_hardware_no_consulta_cpuinfo_hasta_leer_vnni(monkeypatch):
    import sys

    from legereocr import hardware

    if sys.platform != "win32":
        pytest.skip("la ruta por API del sistema es la de Windows")
    llamadas = []

    def falso():
        llamadas.append(1)
        return "CPU falso", frozenset({"avx512_vnni"})

    monkeypatch.setattr(hardware, "_info_cpuid", falso)
    hw = hardware.detectar_hardware()
    assert hw["nucleos_fisicos"] >= 1 and isinstance(hw["avx2"], bool)
    assert hw["nombre_cpu"] and hw["metodo_nucleos"] == "api_windows"
    assert llamadas == []              # nada de CPUID para construir el perfil
    assert hw.get("vnni") is True      # se resuelve al leerlo...
    assert hw["vnni"] is True and llamadas == [1]   # ...una sola vez
    assert set(hw) == set(hw.copy())


def test_arena_y_spinning_se_activan_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_ARENA", "1")
    monkeypatch.setenv("LEGERE_SPINNING", "1")
    perfil = resolver_perfil("auto", HW_SERVIDOR)
    assert perfil.arena is True and perfil.spinning is True
    monkeypatch.setenv("LEGERE_ARENA", "0")
    assert resolver_perfil("auto", HW_SERVIDOR).arena is False


def test_arena_apagado_por_defecto_en_todos_los_perfiles(tmp_path):
    for nombre in ("minimo", "equilibrado", "maximo"):
        p = resolver_perfil(nombre, dict(HW_SERVIDOR, ram_disponible_mb=58000),
                            modelos_dir=tmp_path)
        assert p.arena is False and p.spinning is False


# ---------------------------------------------------------------------------
# Límites de contenedor (cgroup v2 / v1 falsos)
# ---------------------------------------------------------------------------

_NOMBRES_CG = {
    "_CG_V2_CPU_MAX": "cpu.max", "_CG_V2_MEM_MAX": "memory.max",
    "_CG_V2_MEM_ACTUAL": "memory.current", "_CG_V2_MEM_STAT": "memory.stat",
    "_CG_V1_CPU_CUOTA": "cpu.cfs_quota_us", "_CG_V1_CPU_PERIODO": "cpu.cfs_period_us",
    "_CG_V1_MEM_MAX": "memory.limit_in_bytes", "_CG_V1_MEM_ACTUAL": "memory.usage_in_bytes",
    "_CG_V1_MEM_STAT": "v1.memory.stat",
}


@pytest.fixture
def cg(monkeypatch, tmp_path):
    """Árbol cgroup falso vacío; ``cg(**archivos)`` escribe {constante: texto}."""
    for const, nombre in _NOMBRES_CG.items():
        monkeypatch.setattr(hardware, const, str(tmp_path / nombre))
    monkeypatch.setattr(hardware, "_LEE_CGROUP", True)
    monkeypatch.setattr(hardware, "_afinidad_hilos", lambda: None)

    def escribir(**archivos):
        for const, texto in archivos.items():
            (tmp_path / _NOMBRES_CG[const]).write_text(texto, encoding="ascii")

    return escribir


def test_cgroup_v2_cuota_de_cpu(cg):
    cg(_CG_V2_CPU_MAX="200000 100000\n")
    assert hardware._hilos_efectivos(24) == (2, {"cpus_cgroup": 2.0})
    cg(_CG_V2_CPU_MAX="150000 100000\n")  # 1.5 CPU -> 2 hilos (techo)
    assert hardware._hilos_efectivos(24)[0] == 2
    cg(_CG_V2_CPU_MAX="10000 100000\n")  # 0.1 CPU -> al menos 1
    assert hardware._hilos_efectivos(24)[0] == 1


def test_cgroup_cuota_no_sube_los_hilos_del_host(cg):
    cg(_CG_V2_CPU_MAX="800000 100000\n")
    assert hardware._hilos_efectivos(4) == (4, {})


def test_cgroup_v1_cuota_de_cpu(cg):
    cg(_CG_V1_CPU_CUOTA="300000\n", _CG_V1_CPU_PERIODO="100000\n")
    assert hardware._hilos_efectivos(24)[0] == 3


@pytest.mark.parametrize("texto", ["max 100000\n", "max\n", "", "basura\n", "x y\n",
                                   "0 100000\n", "-5 100000\n", "100000 0\n"])
def test_cgroup_v2_cpu_sin_limite_o_basura(cg, texto):
    cg(_CG_V2_CPU_MAX=texto)
    assert hardware._hilos_efectivos(24) == (24, {})


@pytest.mark.parametrize("cuota,periodo", [("-1", "100000"), ("abc", "100000"),
                                           ("200000", "xyz"), ("200000", "0")])
def test_cgroup_v1_cpu_sin_limite_o_basura(cg, cuota, periodo):
    cg(_CG_V1_CPU_CUOTA=cuota, _CG_V1_CPU_PERIODO=periodo)
    assert hardware._hilos_efectivos(24) == (24, {})


def test_cgroup_ausente_no_cambia_nada(cg):
    assert hardware._hilos_efectivos(24) == (24, {})
    assert hardware._memoria_cgroup() is None
    assert hardware._con_limite_de_memoria(64000, 50000) == (64000, 50000)


def test_afinidad_reduce_hilos(cg, monkeypatch):
    monkeypatch.setattr(hardware, "_afinidad_hilos", lambda: 6)
    assert hardware._hilos_efectivos(24) == (6, {"afinidad": 6})
    cg(_CG_V2_CPU_MAX="200000 100000")  # gana el mínimo
    assert hardware._hilos_efectivos(24)[0] == 2


def test_cgroup_v2_memoria_con_cache_inactiva(cg):
    gb = 1 << 30
    cg(_CG_V2_MEM_MAX=str(3 * gb), _CG_V2_MEM_ACTUAL=str(gb),
       _CG_V2_MEM_STAT=f"anon 1\ninactive_file {gb // 2}\n")
    assert hardware._memoria_cgroup() == (3 * gb, gb // 2)
    # límite 3 GB, uso real 0.5 GB -> disponible 2.5 GB aunque el host tenga más
    assert hardware._con_limite_de_memoria(64000, 50000) == (3072, 2560)


def test_cgroup_v1_memoria(cg):
    gb = 1 << 30
    cg(_CG_V1_MEM_MAX=str(2 * gb), _CG_V1_MEM_ACTUAL=str(gb))
    assert hardware._con_limite_de_memoria(64000, 50000) == (2048, 1024)


@pytest.mark.parametrize("texto", ["max\n", "9223372036854771712\n", "basura\n", "0\n",
                                   "-1\n", ""])
def test_cgroup_memoria_sin_limite_o_absurda(cg, texto):
    cg(_CG_V2_MEM_MAX=texto, _CG_V1_MEM_MAX=texto)
    assert hardware._memoria_cgroup() is None
    assert hardware._con_limite_de_memoria(64000, 50000) == (64000, 50000)


def test_cgroup_limite_mayor_que_el_host_no_aplica(cg):
    cg(_CG_V2_MEM_MAX=str(128 << 30))
    assert hardware._con_limite_de_memoria(64000, 50000) == (64000, 50000)


def test_cgroup_uso_mayor_que_limite_no_da_negativo(cg):
    cg(_CG_V2_MEM_MAX=str(1 << 30), _CG_V2_MEM_ACTUAL=str(2 << 30))
    assert hardware._con_limite_de_memoria(64000, 50000) == (1024, 0)


def test_detectar_hardware_expone_limite_contenedor(cg, monkeypatch):
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(hardware, "_memoria_windows", lambda: (65536, 50000))
    monkeypatch.setattr(hardware, "_memoria_proc", lambda: (65536, 50000))
    assert detectar_hardware()["limite_contenedor"] is None
    cg(_CG_V2_CPU_MAX="200000 100000", _CG_V2_MEM_MAX=str(3 << 30))
    hw = detectar_hardware()
    assert hw["hilos_logicos"] == 2 and hw["nucleos_fisicos"] <= 2
    assert hw["ram_total_mb"] == 3072 and hw["ram_disponible_mb"] <= 3072
    assert hw["limite_contenedor"] == {"hilos": 2, "ram_total_mb": 3072,
                                       "cpus_cgroup": 2.0, "memoria_mb": 3072}
    assert ram_disponible_mb() <= 3072


def test_perfil_auto_en_contenedor_chico_no_da_maximo(cg, monkeypatch, tmp_path):
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(hardware, "_memoria_windows", lambda: (65536, 50000))
    monkeypatch.setattr(hardware, "_memoria_proc", lambda: (65536, 50000))
    cg(_CG_V2_CPU_MAX="200000 100000", _CG_V2_MEM_MAX=str(3 << 30))
    perfil = resolver_perfil("auto", detectar_hardware(), modelos_dir=tmp_path)
    assert perfil.nombre != "maximo"
    assert perfil.workers * perfil.intra_op <= 2


def test_arena_rec_por_defecto_y_entorno(monkeypatch, tmp_path):
    hw = dict(HW_SERVIDOR, ram_disponible_mb=58000)
    for nombre, esperado in (("minimo", False), ("equilibrado", True), ("maximo", True)):
        assert resolver_perfil(nombre, hw, modelos_dir=tmp_path).arena_rec is esperado
    monkeypatch.setenv("LEGERE_ARENA", "0")                 # RAM plana: apaga también el del rec
    assert resolver_perfil("maximo", hw, modelos_dir=tmp_path).arena_rec is False
    monkeypatch.setenv("LEGERE_ARENA_REC", "1")             # ...salvo que se pida el del rec
    assert resolver_perfil("maximo", hw, modelos_dir=tmp_path).arena_rec is True
    monkeypatch.delenv("LEGERE_ARENA")
    monkeypatch.setenv("LEGERE_ARENA_REC", "0")
    assert resolver_perfil("maximo", hw, modelos_dir=tmp_path).arena_rec is False


def test_umbral_de_auto_es_5_gb_y_explica_por_que():
    """Medido: equilibrado con tablas pico 2.6-2.95 GB = <= 60 % de 5 GB. Un '6 GB' real reporta ~5.7 GB."""
    from legereocr.perfiles import explicar_auto
    assert resolver_perfil("auto", dict(HW_LAPTOP, ram_total_mb=5836)).nombre == "equilibrado"
    assert resolver_perfil("auto", dict(HW_LAPTOP, ram_total_mb=5120)).nombre == "equilibrado"
    assert resolver_perfil("auto", dict(HW_LAPTOP, ram_total_mb=5119)).nombre == "minimo"
    assert explicar_auto(HW_ESCASO) .startswith("auto → minimo: RAM total 4.0 GB < 5 GB")
    contenedor = dict(HW_ESCASO, limite_contenedor={"hilos": 2, "ram_total_mb": 4096, "memoria_mb": 4096})
    assert "límite del contenedor" in explicar_auto(contenedor)
    assert explicar_auto(HW_SERVIDOR) == "auto → equilibrado: RAM total 64.0 GB >= 5 GB"


def test_auto_deja_en_el_log_por_que_eligio(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="legereocr.perfiles"):
        resolver_perfil("auto", HW_ESCASO)
    assert any("auto → minimo: RAM total 4.0 GB < 5 GB" in r.getMessage() for r in caplog.records)
