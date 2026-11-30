"""``legere ocr --json``: bloques, campos (capa relacional) y tablas serializadas."""

from __future__ import annotations

import json

from legereocr.cli import _documento_json, main
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Documento, Pagina, Transformacion

from tests.test_cli import TEXTOS_PAGINAS, _args_basicos, _pdf_nativo


def _json_de(argv, capsys) -> dict:
    assert main(argv) == 0
    return json.loads(capsys.readouterr().out)


def test_ocr_json_trae_bloques_como_analizar(tmp_path, capsys):
    pdf = _pdf_nativo(tmp_path / "d.pdf", TEXTOS_PAGINAS[:1])
    datos = _json_de(["ocr", str(pdf), *_args_basicos(tmp_path)], capsys)
    pagina = datos["paginas"][0]
    assert "bloques" in pagina and "campos" in pagina
    assert pagina["bloques"], "la capa relacional debe poblar bloques"


def test_ocr_json_respeta_legere_relaciones_0(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LEGERE_RELACIONES", "0")
    pdf = _pdf_nativo(tmp_path / "d.pdf", TEXTOS_PAGINAS[:1])
    datos = _json_de(["ocr", str(pdf), *_args_basicos(tmp_path)], capsys)
    assert datos["paginas"][0]["bloques"] == []


def test_ocr_tablas_flag_existe_y_pasa_a_analizar(tmp_path, capsys, monkeypatch):
    llamadas = []
    from legereocr.api import Legere

    original = Legere.analizar

    def espia(self, *a, **k):
        llamadas.append(k.get("tablas"))
        return original(self, *a, **{**k, "tablas": False})

    monkeypatch.setattr(Legere, "analizar", espia)
    pdf = _pdf_nativo(tmp_path / "d.pdf", TEXTOS_PAGINAS[:1])
    _json_de(["ocr", str(pdf), "--tablas", *_args_basicos(tmp_path)], capsys)
    assert llamadas == [True]


def test_documento_json_serializa_tablas_solo_donde_hay():
    tabla = Tabla(region=(0, 0, 10, 10), confianza_region=0.9, n_filas=1, n_columnas=1,
                  celdas=[Celda(fila=0, columna=0, texto="x", rowspan=1, colspan=1, caja=(0, 0, 1, 1), confianza=0.9, conf_estructura=0.9, conf_ocr=0.9)], encabezados=["x"], registros=[])
    con, sin = (Pagina(indice=i, ancho=10, alto=10, lineas=[], transformacion=Transformacion())
                for i in (0, 1))
    con.tablas = [tabla]
    datos = _documento_json(Documento(paginas=[con, sin], ruta="x", version_pipeline="t"))
    assert datos["paginas"][0]["tablas"][0]["encabezados"] == ["x"]
    assert "tablas" not in datos["paginas"][1]
    json.dumps(datos)   # serializable


def test_documento_json_serializa_graficos_solo_donde_hay():
    from legereocr.graficos.modelo import Grafico, ValorGrafico

    g = Grafico(tipo="barras_v", caja=(0, 0, 10, 10), categorias=["A"], series=[""], confianza=0.9, origen="modelo",
                valores=[ValorGrafico("A", "", 3.0, 0.9, origen="modelo")])
    con, sin = (Pagina(indice=i, ancho=10, alto=10, lineas=[], transformacion=Transformacion()) for i in (0, 1))
    con.graficos = [g]
    sin.graficos = []
    datos = _documento_json(Documento(paginas=[con, sin], ruta="x", version_pipeline="t"))
    assert datos["paginas"][0]["graficos"][0]["valores"][0]["valor"] == 3.0
    assert datos["paginas"][0]["graficos"][0]["origen"] == "modelo"
    assert "graficos" not in datos["paginas"][1]
    json.dumps(datos)
    from legereocr._ingles import traducir_claves
    en = traducir_claves(datos, "en")["pages"][0]["charts"][0]
    assert en["values"][0]["category_name"] == "A" and en["categories"] == ["A"]


def _campo(**extra):
    from legereocr.tipos import Campo
    return Campo(etiqueta="NIT", valor="900", caja_etiqueta=(0, 0, 1, 1), caja_valor=(2, 0, 3, 1),
                 confianza=0.9, **extra)


def test_campos_sin_dominio_no_exponen_atributos_de_dominio():
    from legereocr.salidas.estructura import _campo_dict
    pagina = Pagina(indice=0, ancho=10, alto=10, lineas=[], transformacion=Transformacion(),
                    campos=[_campo()])
    campo_cli = _documento_json(Documento(paginas=[pagina], ruta="x", version_pipeline="t"))["paginas"][0]["campos"][0]
    for campo in (campo_cli, _campo_dict(_campo())):
        assert set(campo) == {"etiqueta", "valor", "caja_etiqueta", "caja_valor", "confianza"}


def test_campos_con_dominio_exponen_solo_lo_que_tiene_valor():
    from legereocr.salidas.estructura import _campo_dict
    completo = _campo(tipo="nit", valido=False, corregido=True, valor_original="9OO")
    parcial = _campo(tipo="fecha")
    pagina = Pagina(indice=0, ancho=10, alto=10, lineas=[], transformacion=Transformacion(),
                    campos=[completo, parcial])
    campos = _documento_json(Documento(paginas=[pagina], ruta="x", version_pipeline="t"))["paginas"][0]["campos"]
    esperado = {"tipo": "nit", "valido": False, "corregido": True, "valor_original": "9OO"}
    assert {k: campos[0][k] for k in esperado} == esperado
    assert {k: v for k, v in campos[1].items() if k in esperado} == {"tipo": "fecha"}
    assert {k: v for k, v in _campo_dict(completo).items() if k in esperado} == esperado
    assert "valido" not in _campo_dict(parcial) and "corregido" not in _campo_dict(parcial)
    json.dumps(campos)
