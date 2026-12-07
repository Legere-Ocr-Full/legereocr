"""Descarga automática a la caché del usuario (primera vez): orden de búsqueda, caché por sistema,
LEGERE_DESCARGA, LEGERE_MODELOS, fallos de red y publicación concurrente. La red va simulada."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import pytest

from legereocr import perfiles
from legereocr.api import Legere, ModelosFaltantesError
from legereocr.motores import descarga
from legereocr.perfiles import candidatas_modelos, carpeta_cache_modelos, resolver_dir_modelos

BASE = ("det_v6_tiny", "rec_latin", "ori_pagina", "ori_linea")


@pytest.fixture
def aislado(monkeypatch, tmp_path):
    """Sin LEGERE_MODELOS, cwd vacío y caché del usuario dentro de tmp_path."""
    monkeypatch.delenv("LEGERE_MODELOS", raising=False)
    monkeypatch.delenv("LEGERE_DET_MODELO", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "casa"))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    junto = Path(perfiles.__file__).resolve().parent.parent / "modelos"     # el repo trae su ./modelos
    original = perfiles._tiene_modelos
    monkeypatch.setattr(perfiles, "_tiene_modelos", lambda c: False if Path(c) == junto else original(c))
    return tmp_path


@pytest.fixture
def red(monkeypatch):
    """Descarga simulada: crea el archivo y su charset; anota las claves pedidas."""
    pedidas: list[str] = []

    def falsa(clave, destino="modelos", **_):
        pedidas.append(clave)
        ruta = Path(destino) / descarga.REGISTRO[clave].archivo
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(b"onnx-falso")
        return ruta, "https://ejemplo.invalido/" + clave

    def charset(destino="modelos"):
        ruta = Path(destino) / "rec_latin_charset.txt"
        ruta.write_text("a\n", encoding="utf-8")
        return ruta, "falso"

    def charset_rec(clave, destino="modelos", **_):
        ruta = Path(destino) / descarga.nombre_charset(clave)
        ruta.write_text("a\n", encoding="utf-8")
        return ruta, "falso"

    monkeypatch.setattr(descarga, "_descargar_clave", falsa)
    monkeypatch.setattr(descarga, "asegurar_charset_latin", charset)
    monkeypatch.setattr(descarga, "asegurar_charset_rec", charset_rec)
    monkeypatch.setenv("LEGERE_DESCARGA", "1")
    return pedidas


@pytest.mark.parametrize("plataforma,esperado", [
    ("win32", ("local", "legereocr", "modelos")),
    ("linux", ("xdg", "legereocr", "modelos")),
    ("darwin", ("casa", "Library", "Caches", "legereocr", "modelos")),
])
def test_cache_por_sistema(aislado, monkeypatch, plataforma, esperado):
    monkeypatch.setattr(perfiles.sys, "platform", plataforma)
    assert carpeta_cache_modelos() == aislado.joinpath(*esperado)


def test_cache_linux_sin_xdg_usa_home(aislado, monkeypatch):
    monkeypatch.setattr(perfiles.sys, "platform", "linux")
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert carpeta_cache_modelos() == aislado / "casa" / ".cache" / "legereocr" / "modelos"


def test_orden_de_busqueda(aislado, monkeypatch):
    cache = carpeta_cache_modelos()
    cands = candidatas_modelos()
    assert cands[0] == Path("modelos") and cands[-1] == cache      # sin LEGERE_MODELOS
    monkeypatch.setenv("LEGERE_MODELOS", str(aislado / "env"))
    assert candidatas_modelos()[0] == aislado / "env"
    assert resolver_dir_modelos(aislado / "arg") == aislado / "arg"     # explícito > entorno
    assert resolver_dir_modelos() == aislado / "env"                    # entorno manda aunque no exista
    monkeypatch.delenv("LEGERE_MODELOS")
    assert resolver_dir_modelos() in (cache, candidatas_modelos()[-2])  # junto al paquete solo en el repo
    (Path("modelos")).mkdir()
    (Path("modelos") / "PP-OCRv6_tiny_det.onnx").write_bytes(b"0")
    assert resolver_dir_modelos() == Path("modelos")                    # ./modelos > caché
    (Path("modelos") / "PP-OCRv6_tiny_det.onnx").unlink()
    cache.mkdir(parents=True)
    (cache / "PP-OCRv6_tiny_det.onnx").write_bytes(b"0")
    if not candidatas_modelos()[-2].is_dir():
        assert resolver_dir_modelos() == cache                          # carpeta vacía no tapa a la caché


def test_baja_solo_lo_que_falta_y_el_charset(aislado, red):
    destino = aislado / "m"
    destino.mkdir()
    (destino / descarga.REGISTRO["ori_pagina"].archivo).write_bytes(b"ya")
    (destino / "rec_latin_charset.txt").write_text("a\n", encoding="utf-8")
    tocadas = descarga.asegurar_modelos(BASE, destino, para="prueba")
    assert "ori_pagina" not in red and sorted(red) == sorted(c for c in BASE if c != "ori_pagina")
    assert tocadas == [c for c in BASE if c != "ori_pagina"]
    assert descarga.faltan_modelos(BASE, destino) == []
    assert descarga.asegurar_modelos(BASE, destino) == []             # segunda vez: nada


def test_aviso_a_stderr_con_mb_y_destino(aislado, red, capsys):
    destino = aislado / "m"
    descarga.asegurar_modelos(("ori_linea",), destino)
    err = capsys.readouterr()
    assert "solo la primera vez" in err.err and str(destino) in err.err and "MB" in err.err
    assert "descargando" not in err.out          # la salida estándar queda limpia para el CLI


@pytest.mark.parametrize("valor", ["0", "false", "no"])
def test_descarga_apagada_no_baja_y_da_error_claro(aislado, red, monkeypatch, valor):
    monkeypatch.setenv("LEGERE_DESCARGA", valor)
    assert descarga.asegurar_modelos(BASE, aislado / "m") == []
    assert red == []
    with pytest.raises(ModelosFaltantesError, match="LEGERE_DESCARGA"):
        Legere(perfil="minimo", workers=1)._asegurar_motores()


def test_legere_sin_nada_baja_a_la_cache(aislado, red):
    ocr = Legere(perfil="minimo", workers=1)
    assert ocr._modelos_dir == carpeta_cache_modelos()
    ocr._descargar_base()
    assert (carpeta_cache_modelos() / "PP-OCRv6_tiny_det.onnx").is_file()
    assert "rec_latin" in red and "ori_linea" in red
    assert {"uvdoc", "layout_v3", "rec_v6_medium"} <= set(red)     # opcionales del camino por defecto
    assert descarga.faltan_modelos(BASE + ("uvdoc", "layout_v3", "rec_v6_medium"), carpeta_cache_modelos()) == []


def test_legere_modelos_fijado_baja_ahi_y_no_a_la_cache(aislado, red, monkeypatch):
    fijada = aislado / "fijada"
    monkeypatch.setenv("LEGERE_MODELOS", str(fijada))
    ocr = Legere(perfil="minimo", workers=1)
    ocr._descargar_base()
    assert (fijada / "latin_PP-OCRv5_rec_mobile.onnx").is_file()
    assert not carpeta_cache_modelos().exists()


def test_fallo_de_red_da_error_claro_sin_parciales(aislado, monkeypatch):
    monkeypatch.setenv("LEGERE_DESCARGA", "1")
    monkeypatch.setattr(descarga, "_abrir", lambda url: (_ for _ in ()).throw(OSError("sin red")))
    monkeypatch.setattr(descarga.time, "sleep", lambda s: None)
    destino = aislado / "m"
    with pytest.raises(descarga.ErrorDescarga) as exc:
        descarga.asegurar_modelos(("ori_linea",), destino)
    assert "No se pudo descargar ori_linea" in str(exc.value) and "LEGERE_DESCARGA=0" in str(exc.value)
    assert [p.name for p in destino.iterdir()] == []             # ni final ni .parcial


def test_legere_sin_red_es_modelos_faltantes(aislado, monkeypatch):
    monkeypatch.setenv("LEGERE_DESCARGA", "1")
    monkeypatch.setattr(descarga, "_abrir", lambda url: (_ for _ in ()).throw(OSError("sin red")))
    monkeypatch.setattr(descarga.time, "sleep", lambda s: None)
    with pytest.raises(ModelosFaltantesError, match="No se pudo descargar"):
        Legere(perfil="minimo", workers=1)._asegurar_motores()


def test_detector_defecto_cae_a_det_mobile_si_su_espejo_falla(aislado, monkeypatch, red):
    original = descarga._descargar_clave

    def selectiva(clave, destino="modelos", **kw):
        if clave == "det_v6_tiny":
            raise descarga.ErrorDescarga("espejo caído")
        return original(clave, destino, **kw)

    monkeypatch.setattr(descarga, "_descargar_clave", selectiva)
    ocr = Legere(perfil="minimo", workers=1)
    ocr._descargar_base()
    assert "det_mobile" in red and ocr._perfil.det_modelo == "det_mobile"


def test_varios_hilos_bajan_una_sola_vez(aislado, red):
    destino = aislado / "m"
    hilos = [threading.Thread(target=descarga.asegurar_modelos, args=(BASE, destino)) for _ in range(6)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert sorted(red) == sorted(c for c in BASE)           # cada clave exactamente una vez


def test_publicacion_concurrente_con_destino_valido_es_exito(tmp_path, monkeypatch):
    final = tmp_path / "m.onnx"
    final.write_bytes(b"contenido")
    tmp = tmp_path / ".m.parcial"
    tmp.write_bytes(b"contenido")
    sha = hashlib.sha256(b"contenido").hexdigest()

    def replace_ocupado(a, b):
        raise PermissionError(32, "en uso por otro proceso")

    monkeypatch.setattr(os, "replace", replace_ocupado)
    descarga._publicar(tmp, final, lambda f: descarga._sha256_archivo(f) == sha)     # no lanza
    with pytest.raises(PermissionError):
        descarga._publicar(tmp, final, lambda f: False)


def test_tablas_bajan_solo_sus_modelos(aislado, red):
    from legereocr.tablas import ExtractorTablas

    ExtractorTablas(aislado / "m")          # las sesiones cargan perezosas: los archivos falsos no se abren
    assert sorted(red) == ["layout_s", "tabla_slanet"]


def test_opcionales_del_camino_por_defecto(aislado, red):
    assert descarga.claves_opcionales_ocr("rec_latin") == ("uvdoc", "layout_v3", "rec_v6_medium")
    assert descarga.claves_opcionales_ocr("rec_v6_small") == ("uvdoc", "layout_v3")
    mb = sum(descarga.REGISTRO[c].bytes_esperados for c in ("uvdoc", "layout_v3", "rec_v6_medium")) / (1 << 20)
    assert 220 < mb < 235


def test_opcionales_fallan_sin_tumbar_el_ocr(aislado, monkeypatch, red, capsys):
    original = descarga._descargar_clave

    def selectiva(clave, destino="modelos", **kw):
        if clave == "uvdoc":
            raise descarga.ErrorDescarga("espejo caído")
        return original(clave, destino, **kw)

    monkeypatch.setattr(descarga, "_descargar_clave", selectiva)
    ocr = Legere(perfil="minimo", workers=1)
    ocr._descargar_base()                                  # no lanza
    assert descarga.faltan_modelos(BASE, ocr._modelos_dir) == []
    assert "opcionales" in capsys.readouterr().err


def test_mejora_baja_jueces_y_uvdoc(aislado, red):
    tocadas = descarga.asegurar_para_mejora()
    assert sorted(tocadas) == sorted(descarga.CLAVES_MEJORA)
    assert descarga.asegurar_para_mejora() == []


# ---------------------------------------------------------------- revisión independiente (0.3.2)
def test_la_descarga_no_desvia_el_stdout_de_otros_hilos(aislado, red, monkeypatch, capsys):
    # redirect_stdout es global: mientras duraba la descarga, lo que OTRO hilo escribía en stdout salía por stderr
    antes = os.sys.stdout
    original = descarga._descargar_clave

    def lenta(clave, destino="modelos", **kw):
        assert os.sys.stdout is antes
        descarga._decir(f"progreso {clave}")
        otro = threading.Thread(target=lambda: print("respuesta-de-otro-hilo"))
        otro.start()
        otro.join()
        return original(clave, destino, **kw)

    monkeypatch.setattr(descarga, "_descargar_clave", lenta)
    descarga.asegurar_modelos(("ori_linea",), aislado / "m")
    salida = capsys.readouterr()
    assert "respuesta-de-otro-hilo" in salida.out and "progreso ori_linea" not in salida.out
    assert "progreso ori_linea" in salida.err and "respuesta-de-otro-hilo" not in salida.err


def test_un_fallo_no_se_reintenta_en_cada_llamada(aislado, monkeypatch):
    # sin red, cada Legere()/página que escala/petición con tablas repetía todos los espejos con sus timeouts
    monkeypatch.setenv("LEGERE_DESCARGA", "1")
    llamadas = []

    def falla(clave, destino="modelos", **_):
        llamadas.append(clave)
        raise OSError("sin red")

    monkeypatch.setattr(descarga, "_descargar_clave", falla)
    destino = aislado / "m"
    with pytest.raises(descarga.ErrorDescarga):
        descarga.asegurar_modelos(("ori_linea",), destino)
    with pytest.raises(descarga.ErrorDescarga, match="no se reintenta"):
        descarga.asegurar_modelos(("ori_linea",), destino)
    assert llamadas == ["ori_linea"]
    monkeypatch.setattr(descarga, "_ESPERA_TRAS_FALLO_S", 0.0)       # pasado el plazo sí se reintenta
    with pytest.raises(descarga.ErrorDescarga, match="sin red"):
        descarga.asegurar_modelos(("ori_linea",), destino)
    assert llamadas == ["ori_linea", "ori_linea"]


def test_solo_la_clave_que_fallo_queda_en_espera(aislado, monkeypatch, red):
    original = descarga._descargar_clave

    def selectiva(clave, destino="modelos", **kw):
        if clave == "uvdoc":
            raise OSError("espejo caído")
        return original(clave, destino, **kw)

    monkeypatch.setattr(descarga, "_descargar_clave", selectiva)
    with pytest.raises(descarga.ErrorDescarga):
        descarga.asegurar_modelos(("uvdoc", "layout_v3"), aislado / "m")
    assert descarga.asegurar_modelos(("layout_v3",), aislado / "m") == ["layout_v3"]


@pytest.mark.parametrize("plataforma,esperado", [
    ("win32", ("casa", "AppData", "Local", "legereocr", "modelos")),
    ("linux", ("casa", ".cache", "legereocr", "modelos")),
])
def test_cache_ignora_variables_relativas(aislado, monkeypatch, plataforma, esperado):
    monkeypatch.setattr(perfiles.sys, "platform", plataforma)
    monkeypatch.setenv("LOCALAPPDATA", "relativa")
    monkeypatch.setenv("XDG_CACHE_HOME", "relativa")
    assert carpeta_cache_modelos() == aislado.joinpath(*esperado)


def test_sin_carpeta_personal_no_hay_cache_y_manda_modelos_local(aislado, monkeypatch):
    def sin_home(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(perfiles.sys, "platform", "linux")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setattr(Path, "home", classmethod(sin_home))
    assert carpeta_cache_modelos() is None
    assert None not in candidatas_modelos()
    assert resolver_dir_modelos() == Path("modelos")


def test_un_modelos_ajeno_en_el_cwd_no_se_elige(aislado):
    ajeno = Path("modelos")
    ajeno.mkdir()
    (ajeno / "yolo.onnx").write_bytes(b"x")                        # otro proyecto: ahí no se bajan 250 MB
    assert resolver_dir_modelos() == carpeta_cache_modelos()
    (ajeno / descarga.REGISTRO["det_v6_tiny"].archivo).write_bytes(b"x")
    assert resolver_dir_modelos() == ajeno


def test_reconocedor_por_idioma_respeta_legere_descarga_0(aislado, monkeypatch, capsys):
    monkeypatch.setenv("LEGERE_DESCARGA", "0")
    monkeypatch.setattr(descarga, "_descargar_clave", lambda *a, **k: pytest.fail("no debía descargar"))
    ocr = Legere(perfil="minimo", workers=1, rec_modelo="rec_korean")
    with pytest.raises(ModelosFaltantesError, match="LEGERE_DESCARGA=0"):
        ocr._asegurar_reconocedor_idioma()
    assert capsys.readouterr().out == ""


def test_servicio_sin_red_arranca_trabajadores_sin_descarga(aislado, monkeypatch, red):
    from types import SimpleNamespace

    from legereocr.servicio import cola, trabajador

    gestor = SimpleNamespace(cfg=SimpleNamespace(modelos=str(aislado / "m"), perfil="minimo"))
    cola.Gestor._bajar_modelos_una_vez(gestor)
    assert gestor._sin_descarga is False                           # todo bajó: los trabajadores pueden bajar tablas

    monkeypatch.setattr(descarga, "_descargar_clave", lambda *a, **k: (_ for _ in ()).throw(OSError("sin red")))
    gestor = SimpleNamespace(cfg=SimpleNamespace(modelos=str(aislado / "otra"), perfil="minimo"))
    cola.Gestor._bajar_modelos_una_vez(gestor)
    assert gestor._sin_descarga is True

    import legereocr.api as api
    monkeypatch.setattr(api, "Legere", lambda **kw: SimpleNamespace(cerrar=lambda: None))
    trabajador.iniciar({"sin_descarga": True, "precalentar": False})
    assert os.environ["LEGERE_DESCARGA"] == "0"                    # el trabajador no repite los espejos
