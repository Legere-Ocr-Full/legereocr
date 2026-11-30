"""Manifiesto de integridad: determinismo, detección de alteración y entrada hostil (sin modelos pesados)."""

import hashlib
import json
from dataclasses import replace

import pytest

from legereocr import manifiesto
from legereocr.manifiesto import ManifiestoError, crear, escribir, verificar
from legereocr.perfiles import resolver_perfil

FECHA = "2026-10-18T12:00:00Z"


@pytest.fixture
def caso(tmp_path):
    origen = tmp_path / "entrada" / "doc original.pdf"
    origen.parent.mkdir()
    origen.write_bytes(b"%PDF-1.4 contenido sintetico\n")
    salida = tmp_path / "salida" / "doc.pdf"
    salida.parent.mkdir()
    salida.write_bytes(b"%PDF-1.4 salida sintetica\n" * 40)
    modelos = tmp_path / "modelos"
    modelos.mkdir()
    return origen, salida, modelos


def _perfil():
    return resolver_perfil("minimo")


def test_manifiesto_contiene_hashes_version_perfil_y_no_rutas_absolutas(caso, tmp_path):
    origen, salida, modelos = caso
    m = crear(origen, [salida], perfil=_perfil(), modelos_dir=modelos, parametros={"modo": "fiel", "ruta": tmp_path / "x"},
              base=salida.parent, fecha=FECHA)
    assert m["formato"] == manifiesto.FORMATO and m["creado"] == FECHA
    assert m["origen"]["sha256"] == hashlib.sha256(origen.read_bytes()).hexdigest()
    assert m["origen"]["nombre"] == "doc original.pdf" and m["salidas"][0]["nombre"] == "doc.pdf"
    assert m["salidas"][0]["bytes"] == salida.stat().st_size
    assert m["perfil"]["nombre"] == "minimo" and m["legere"]["version"]
    assert all(e["presente"] is False for e in m["modelos"]) and {"ori_pagina", "ori_linea"} <= {e["clave"] for e in m["modelos"]}
    assert str(tmp_path) not in json.dumps(m)                 # ninguna ruta absoluta del usuario


def test_rutas_absolutas_solo_si_se_piden(caso):
    origen, salida, modelos = caso
    m = crear(origen, [salida], rutas_absolutas=True, fecha=FECHA)
    assert m["origen"]["nombre"] == str(origen.resolve())


def test_mismo_entrada_mismo_manifiesto_byte_a_byte(caso, tmp_path):
    origen, salida, modelos = caso
    a = escribir(crear(origen, [salida], perfil=_perfil(), modelos_dir=modelos, fecha=FECHA), tmp_path / "a.json")
    b = escribir(crear(origen, [salida], perfil=_perfil(), modelos_dir=modelos, fecha=FECHA), tmp_path / "b.json")
    assert a.read_bytes() == b.read_bytes()


def test_modelo_presente_lleva_sha_y_marca_fijado(caso):
    origen, salida, modelos = caso
    from legereocr.motores.descarga import REGISTRO, ruta_modelo
    perfil = _perfil()
    ruta_modelo(perfil.det_modelo, modelos).write_bytes(b"no es el modelo oficial")
    m = crear(origen, [salida], perfil=perfil, modelos_dir=modelos, fecha=FECHA)
    det = next(e for e in m["modelos"] if e["clave"] == perfil.det_modelo)
    assert det["presente"] and det["sha256"] == hashlib.sha256(b"no es el modelo oficial").hexdigest()
    assert det["fijado"] is (False if REGISTRO[perfil.det_modelo].sha256_conocidos else None)


def test_verificacion_ok_y_deteccion_de_alteracion_de_un_byte(caso, tmp_path):
    origen, salida, modelos = caso
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA), salida.parent / "doc.pdf.manifiesto.json")
    v = verificar(ruta, origen=origen)
    assert v.ok and v.huella_ok and v.firma == "ausente"
    datos = bytearray(salida.read_bytes())
    datos[10] ^= 0x01
    salida.write_bytes(bytes(datos))
    v = verificar(ruta, origen=origen)
    assert not v.ok and any(i["estado"] == "alterado" and i["rol"] == "salida" for i in v.items)
    # el origen cambiado también se detecta
    salida.write_bytes(bytes(datos[:10] + bytes([datos[10] ^ 0x01]) + datos[11:]))
    assert verificar(ruta, origen=origen).ok
    origen.write_bytes(origen.read_bytes() + b" ")
    assert not verificar(ruta, origen=origen).ok


def test_archivo_faltante(caso):
    origen, salida, _ = caso
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA), salida.parent / "m.json")
    salida.unlink()
    v = verificar(ruta, origen=origen)
    assert not v.ok and any(i["estado"] == "faltante" for i in v.items)


def test_manifiesto_editado_a_mano_rompe_la_huella(caso):
    origen, salida, _ = caso
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA), salida.parent / "m.json")
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    datos["creado"] = "2020-01-01T00:00:00Z"
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    v = verificar(ruta, origen=origen)
    assert not v.huella_ok and not v.ok


def test_firma_hmac(caso):
    origen, salida, _ = caso
    clave = b"clave de prueba sintetica"
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA, clave=clave), salida.parent / "m.json")
    assert verificar(ruta, origen=origen, clave=clave).firma == "valida"
    assert verificar(ruta, origen=origen).firma == "no_verificada"
    v = verificar(ruta, origen=origen, clave=b"otra clave")
    assert v.firma == "invalida" and not v.ok
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    assert "clave" not in json.dumps(datos)


@pytest.mark.parametrize("nombre", ["../fuera.txt", "..\\fuera.txt", "/etc/passwd", "C:\\Windows\\win.ini", "a/../../b",
                                    "NUL", "con.txt", "x:y", "", "a\x00b", "carpeta/", "..", "x" * 500])
def test_nombres_hostiles_no_se_abren(caso, nombre):
    origen, salida, _ = caso
    m = crear(origen, [salida], base=salida.parent, fecha=FECHA)
    m["salidas"][0]["nombre"] = nombre
    m["huella"] = manifiesto.huella_de(m)
    ruta = salida.parent / "hostil.json"
    ruta.write_text(json.dumps(m), encoding="utf-8")
    v = verificar(ruta, origen=origen)
    item = next(i for i in v.items if i["rol"] == "salida")
    assert item["estado"] == "invalido" and not v.ok


def test_enlace_o_ruta_que_escapa_de_la_base(caso, tmp_path):
    origen, salida, _ = caso
    fuera = tmp_path / "fuera.bin"
    fuera.write_bytes(b"secreto")
    m = crear(origen, [salida], base=salida.parent, fecha=FECHA)
    m["salidas"] = [{"nombre": "sub/../../fuera.bin", "bytes": 7, "sha256": hashlib.sha256(b"secreto").hexdigest()}]
    m["huella"] = manifiesto.huella_de(m)
    ruta = salida.parent / "m.json"
    ruta.write_text(json.dumps(m), encoding="utf-8")
    assert verificar(ruta, origen=origen).items[1]["estado"] == "invalido"


def test_manifiesto_ilegible_o_de_otro_formato(tmp_path):
    for contenido in ["no json", "[]", json.dumps({"formato": "otro"}), "{" * 5000, json.dumps({"formato": manifiesto.FORMATO, "salidas": 3})]:
        r = tmp_path / "m.json"
        r.write_text(contenido, encoding="utf-8")
        with pytest.raises(ManifiestoError):
            verificar(r)
    with pytest.raises(ManifiestoError):
        verificar(tmp_path / "no_existe.json")


def test_tope_de_bytes_del_archivo(caso, monkeypatch):
    origen, salida, _ = caso
    monkeypatch.setenv("LEGERE_MAX_BYTES", "10")
    with pytest.raises(Exception) as e:
        crear(origen, [salida], fecha=FECHA)
    assert "bytes" in str(e.value)


def test_origen_inexistente():
    with pytest.raises(ManifiestoError):
        crear("no_existe.pdf", [], fecha=FECHA)


def test_entorno_oculta_rutas(caso, monkeypatch):
    origen, salida, _ = caso
    monkeypatch.setenv("LEGERE_MODELOS", r"C:\Users\alguien\modelos")
    monkeypatch.setenv("LEGERE_ARENA", "0")
    m = crear(origen, [salida], fecha=FECHA)
    assert m["entorno"]["LEGERE_MODELOS"] == "<ruta>" and m["entorno"]["LEGERE_ARENA"] == "0"


def test_cli_verificar_y_codigos_de_salida(caso, capsys):
    from legereocr.cli import main
    origen, salida, modelos = caso
    ruta = escribir(crear(origen, [salida], base=salida.parent, fecha=FECHA), salida.parent / "m.json")
    assert main(["verificar", str(ruta), "--origen", str(origen), "--modelos", str(modelos)]) == 0
    assert "INTEGRO" in capsys.readouterr().out
    salida.write_bytes(b"alterado")
    assert main(["verificar", str(ruta), "--origen", str(origen), "--modelos", str(modelos), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert main(["verificar", str(salida.parent / "nada.json")]) == 2


def test_cli_manifiesto_en_ocr_exige_json(capsys):
    from legereocr.cli import main
    assert main(["ocr", "x.pdf", "--manifiesto"]) == 2
    assert "--json" in capsys.readouterr().err


def test_api_legere_manifiesto_y_cli_manifiesto_en_ocr_json(caso, tmp_path):
    from legereocr import Legere
    origen, salida, modelos = caso
    with Legere(perfil="minimo", modelos_dir=modelos) as ocr:
        ruta = ocr.manifiesto(origen, [salida], parametros={"modo": "fiel"})
    assert ruta.name == "doc.pdf.manifiesto.json" and ruta.parent == salida.parent
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    assert datos["perfil"]["nombre"] == "minimo" and datos["parametros"] == {"modo": "fiel"}
    assert verificar(ruta, origen=origen, modelos_dir=modelos).ok
