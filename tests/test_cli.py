"""Tests del CLI ``legere``: parseo de ``--paginas``, códigos de salida y subcomandos.

Sin modelos ONNX: los subcomandos se ejercitan con PDFs nativos sintéticos
(pikepdf) e imágenes PIL; ``pdf`` y ``layout`` mockean las funciones del módulo de salidas
SALIDAS (el verificador cablea el conjunto real). Dos tests usan subprocess
(``python -m legereocr.cli``) para validar el empaquetado y la salida UTF-8.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pikepdf
import pytest
from PIL import Image

from legereocr import Documento
from legereocr.cli import _tramos, main, parsear_paginas
from legereocr.tipos import Pagina, Transformacion

RAIZ = Path(__file__).resolve().parent.parent

# > 50 caracteres por página: capa de texto nativa útil de verdad (si no, OCR).
TEXTOS_PAGINAS = [
    "Cláusula primera: el contratista entregará los informes según lo pactado.",
    "Cláusula segunda: el valor asciende a veinte millones de pesos colombianos.",
    "Cláusula tercera: la supervisión queda a cargo de la entidad contratante.",
]


def _pdf_nativo(ruta: Path, textos_por_pagina: list[str]) -> Path:
    """PDF con capa de texto nativa (Helvetica WinAnsi), una página por texto."""
    with pikepdf.new() as doc:
        for texto in textos_por_pagina:
            doc.add_blank_page(page_size=(612, 792))
            pagina = doc.pages[-1]
            fuente = doc.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                BaseFont=pikepdf.Name.Helvetica,
                Encoding=pikepdf.Name.WinAnsiEncoding))
            pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente))
            escapado = (texto.replace("\\", r"\\")
                        .replace("(", r"\(").replace(")", r"\)"))
            pagina.Contents = doc.make_indirect(pikepdf.Stream(
                doc, ("BT /F1 11 Tf 72 700 Td (" + escapado + ") Tj ET")
                .encode("cp1252")))
        doc.save(ruta)
    return ruta


def _args_basicos(tmp_path: Path) -> list[str]:
    """Opciones comunes: perfil determinista y modelos_dir inocuo (PDF nativo no los usa)."""
    return ["--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")]


# ------------------------------ parsear_paginas ------------------------------

@pytest.mark.parametrize("especificacion, esperado", [
    ("3", slice(2, 3)),
    ("1-5", slice(0, 5)),
    ("4-", slice(3, None)),
    ("-3", slice(0, 3)),
    ("-", slice(0, None)),                  # todas, explícitamente
    ("1-5,8", [0, 1, 2, 3, 4, 7]),
    ("8,1-5", [0, 1, 2, 3, 4, 7]),          # el orden de entrada no importa
    ("1,3,5", [0, 2, 4]),
    (" 2 , 4 ", [1, 3]),                    # espacios tolerados
    ("1-3,4-6", slice(0, 6)),               # tramos adyacentes se fusionan a slice
    ("2,2,3", slice(1, 3)),                 # duplicados colapsan
])
def test_parsear_paginas_validas(especificacion, esperado):
    assert parsear_paginas(especificacion) == esperado


@pytest.mark.parametrize("especificacion", [
    "0", "abc", "5-2", "", "  ", "1-,5", "4-,8", "1,,2", ",1", "1.5", "3--5", "-0",
])
def test_parsear_paginas_invalidas(especificacion):
    with pytest.raises(argparse.ArgumentTypeError):
        parsear_paginas(especificacion)


def test_parsear_paginas_lista_desmesurada():
    with pytest.raises(argparse.ArgumentTypeError, match="desmesurada"):
        parsear_paginas("1-99999999,200000000")


def test_tramos_para_el_motor():
    """El motor solo acepta slices: la lista se parte en tramos contiguos."""
    assert _tramos(None) == [None]
    assert _tramos(slice(1, 3)) == [slice(1, 3)]
    assert _tramos([5]) == [slice(5, 6)]
    assert _tramos([0, 1, 2, 4, 7, 8]) == [slice(0, 3), slice(4, 5), slice(7, 9)]


# ------------------------------ códigos de salida ------------------------------

def test_sin_argumentos_imprime_ayuda(capsys):
    assert main([]) == 0
    salida = capsys.readouterr().out
    for subcomando in ("info", "texto", "ocr", "pdf", "layout"):
        assert subcomando in salida


def test_subcomando_desconocido_exit_2():
    with pytest.raises(SystemExit) as excinfo:
        main(["inexistente"])
    assert excinfo.value.code == 2


def test_ruta_faltante_exit_2():
    with pytest.raises(SystemExit) as excinfo:
        main(["texto"])
    assert excinfo.value.code == 2


def test_paginas_invalidas_exit_2():
    with pytest.raises(SystemExit) as excinfo:
        main(["ocr", "documento.pdf", "--paginas", "0"])
    assert excinfo.value.code == 2


def test_archivo_inexistente_exit_1(tmp_path, capsys):
    codigo = main(["texto", str(tmp_path / "fantasma.pdf")] + _args_basicos(tmp_path))
    assert codigo == 1
    error = capsys.readouterr().err
    assert "legere: error" in error and "no existe" in error


def test_ocr_sin_modelos_exit_1(tmp_path, capsys):
    """Una imagen exige OCR: sin modelos ONNX el error de entorno llega claro."""
    ruta = tmp_path / "pagina.png"
    Image.new("RGB", (300, 100), "white").save(ruta)
    codigo = main(["ocr", str(ruta)] + _args_basicos(tmp_path))
    assert codigo == 1
    assert "Faltan modelos ONNX" in capsys.readouterr().err


# ------------------------------ info ------------------------------

def test_info_no_explota(capsys):
    assert main(["info"]) == 0
    salida = capsys.readouterr().out
    assert "Hardware detectado" in salida
    assert "Perfil auto resuelto" in salida
    assert "RAM" in salida and "VNNI" in salida


def test_info_reporta_capacidades(capsys, monkeypatch):
    """``legere info`` dice qué capas opcionales están listas (sí/no honestos)."""
    assert main(["info"]) == 0
    salida = capsys.readouterr().out
    assert "Capacidades opcionales" in salida
    assert "Relaciones (bloques/campos): sí" in salida
    assert "Tablas como registros:" in salida
    assert "Beam + hotwords:" in salida
    # El "sí/no" de tablas refleja los artefactos REALES de la carpeta:
    # apuntando a una carpeta vacía debe decir "no" con la receta de descarga.
    monkeypatch.setenv("LEGERE_MODELOS", str(Path(__file__).parent / "no_existe"))
    assert main(["info"]) == 0
    salida = capsys.readouterr().out
    assert "Tablas como registros:       no (faltan layout_s+tabla_slanet" in salida


# ------------------------------ texto ------------------------------

def test_texto_pdf_nativo(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS)
    assert main(["texto", str(ruta)] + _args_basicos(tmp_path)) == 0
    salida = capsys.readouterr().out
    assert "Cláusula primera" in salida and "contratista" in salida
    assert salida.index("primera") < salida.index("segunda") < salida.index("tercera")
    assert "\n\n" in salida              # línea en blanco entre páginas


def test_texto_con_rango_de_paginas(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS)
    assert main(["texto", str(ruta), "--paginas", "2"] + _args_basicos(tmp_path)) == 0
    salida = capsys.readouterr().out
    assert "segunda" in salida
    assert "primera" not in salida and "tercera" not in salida


def test_texto_pdf_cifrado_y_opcion_password(tmp_path, capsys):
    """Sin --password un PDF cifrado falla claro (exit 1); con ella funciona."""
    claro = _pdf_nativo(tmp_path / "claro.pdf", TEXTOS_PAGINAS[:1])
    ruta = tmp_path / "cifrado.pdf"
    with pikepdf.open(claro) as doc:
        doc.save(ruta, encryption=pikepdf.Encryption(user="clave42", owner="clave42"))

    assert main(["texto", str(ruta)] + _args_basicos(tmp_path)) == 1
    capturado = capsys.readouterr()
    assert "PdfCifradoError" in capturado.err and "cifrado" in capturado.err

    assert main(["texto", str(ruta), "--password", "clave42"]
                + _args_basicos(tmp_path)) == 0
    assert "Cláusula primera" in capsys.readouterr().out


def test_texto_con_lista_no_contigua(tmp_path, capsys):
    """"1,3" se procesa como dos tramos del motor, en orden y sin la página 2."""
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS)
    assert main(["texto", str(ruta), "--paginas", "1,3"] + _args_basicos(tmp_path)) == 0
    salida = capsys.readouterr().out
    assert "primera" in salida and "tercera" in salida
    assert "segunda" not in salida
    assert salida.index("primera") < salida.index("tercera")


# ------------------------------ ocr ------------------------------

def test_ocr_json_a_stdout(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato_año.pdf", TEXTOS_PAGINAS[:1])
    assert main(["ocr", str(ruta)] + _args_basicos(tmp_path)) == 0
    crudo = capsys.readouterr().out
    datos = json.loads(crudo)
    assert datos["version_pipeline"]
    assert datos["ruta"] == str(ruta)
    assert len(datos["paginas"]) == 1
    pagina = datos["paginas"][0]
    assert pagina["origen_texto"] == "nativo"
    assert "contratista" in pagina["lineas"][0]["texto"]
    assert "año" in crudo and "\\u00f1" not in crudo   # ensure_ascii=False


def test_ocr_json_a_archivo_y_resumen(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS)
    destino = tmp_path / "salida.json"
    codigo = main(["ocr", str(ruta), "--json", str(destino), "--resumen",
                   "--paginas", "1-2"] + _args_basicos(tmp_path))
    assert codigo == 0
    contenido = destino.read_text(encoding="utf-8")
    assert "\n " in contenido                       # indent=1
    datos = json.loads(contenido)
    assert [p["indice"] for p in datos["paginas"]] == [0, 1]
    consola = capsys.readouterr()
    assert "página" in consola.out and "nativo" in consola.out
    assert "total: 2 página(s)" in consola.out
    assert "{" not in consola.out                   # el JSON no se mezcla con la tabla
    assert "JSON escrito" in consola.err


def test_ocr_resumen_sin_json_omite_el_volcado(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    assert main(["ocr", str(ruta), "--resumen"] + _args_basicos(tmp_path)) == 0
    salida = capsys.readouterr().out
    assert "origen" in salida and "{" not in salida


def test_ocr_json_carpeta_inexistente_falla_antes_de_procesar(tmp_path, capsys):
    """Un --json hacia una carpeta inexistente es error de uso y falla rápido."""
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    codigo = main(["ocr", str(ruta), "--json", str(tmp_path / "no" / "salida.json")]
                  + _args_basicos(tmp_path))
    assert codigo == 2
    assert "no existe la carpeta" in capsys.readouterr().err


def test_seleccion_fuera_de_rango_avisa(tmp_path, capsys):
    """--paginas más allá del documento: exit 0 pero con aviso, nunca silencio."""
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    assert main(["texto", str(ruta), "--paginas", "9"] + _args_basicos(tmp_path)) == 0
    consola = capsys.readouterr()
    assert consola.out == ""
    assert "no coincide con ninguna página" in consola.err


def test_ocr_json_jamas_sobrescribe_la_entrada(tmp_path, capsys):
    """--json apuntando al documento de entrada lo destruiría: exit 2 sin tocarlo."""
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    contenido_original = ruta.read_bytes()
    codigo = main(["ocr", str(ruta), "--json", str(ruta)] + _args_basicos(tmp_path))
    assert codigo == 2
    assert "jamás se sobrescribe" in capsys.readouterr().err
    assert ruta.read_bytes() == contenido_original


def test_ocr_json_a_carpeta_existente_exit_2_sin_pagar_ocr(tmp_path, capsys):
    """--json hacia un directorio: error de uso ANTES de procesar (la entrada es
    una imagen sin modelos: si el OCR llegara a correr, el exit sería 1)."""
    ruta = tmp_path / "pagina.png"
    Image.new("RGB", (300, 100), "white").save(ruta)
    carpeta = tmp_path / "salida_dir"
    carpeta.mkdir()
    codigo = main(["ocr", str(ruta), "--json", str(carpeta)] + _args_basicos(tmp_path))
    assert codigo == 2
    assert "es una carpeta" in capsys.readouterr().err


def test_ocr_json_guion_fuerza_stdout_con_resumen(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    codigo = main(["ocr", str(ruta), "--json", "-", "--resumen"]
                  + _args_basicos(tmp_path))
    assert codigo == 0
    salida = capsys.readouterr().out
    assert salida.lstrip().startswith("{")          # JSON primero...
    assert "total: 1 página(s)" in salida           # ...y la tabla después


# ------------------------------ pdf ------------------------------

def _instalar_pdf_buscable_falso(monkeypatch, llamadas: list):
    def falso(documento, pdf_origen, salida, modo="fiel", imagenes=None,
              mrc_lite=False, pdfa=False, **_opciones):
        llamadas.append((documento, pdf_origen, salida))
        Path(salida).write_bytes(b"%PDF-1.7 sintetico")
    # Se parchea el MÓDULO obtenido por importlib: el paquete salidas exporta
    # la función con el mismo nombre y el string "legereocr.salidas.pdf_buscable"
    # resolvería a la función (atributo del paquete), no al módulo. La fachada
    # ``Legere.pdf_buscable`` (la ruta real del CLI) importa el nombre dentro
    # del método, así que también recibe el falso.
    modulo = importlib.import_module("legereocr.salidas.pdf_buscable")
    monkeypatch.setattr(modulo, "pdf_buscable", falso)


def test_pdf_nombre_por_defecto_y_sufijo_2(tmp_path, monkeypatch, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    llamadas: list = []
    _instalar_pdf_buscable_falso(monkeypatch, llamadas)

    assert main(["pdf", str(ruta)] + _args_basicos(tmp_path)) == 0
    esperado = tmp_path / "contrato_buscable.pdf"
    documento, origen, salida = llamadas[0]
    assert isinstance(documento, Documento)
    assert documento.paginas and origen == str(ruta) and salida == str(esperado)
    assert esperado.exists()
    assert capsys.readouterr().out.strip() == str(esperado)

    # segunda corrida: la salida existente NO se pisa, se añade _2
    assert main(["pdf", str(ruta)] + _args_basicos(tmp_path)) == 0
    assert llamadas[1][2] == str(tmp_path / "contrato_buscable_2.pdf")


def test_pdf_salida_explicita(tmp_path, monkeypatch, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    llamadas: list = []
    _instalar_pdf_buscable_falso(monkeypatch, llamadas)
    destino = tmp_path / "resultado.pdf"
    assert main(["pdf", str(ruta), "-o", str(destino)] + _args_basicos(tmp_path)) == 0
    assert llamadas[0][2] == str(destino)
    assert capsys.readouterr().out.strip() == str(destino)


def test_pdf_jamas_sobrescribe_el_original(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    contenido_original = ruta.read_bytes()
    codigo = main(["pdf", str(ruta), "-o", str(ruta)] + _args_basicos(tmp_path))
    assert codigo == 2
    assert "jamás se sobrescribe" in capsys.readouterr().err
    assert ruta.read_bytes() == contenido_original


def test_pdf_salida_en_carpeta_inexistente_exit_2(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    codigo = main(["pdf", str(ruta), "-o", str(tmp_path / "no" / "r.pdf")]
                  + _args_basicos(tmp_path))
    assert codigo == 2
    assert "no existe la carpeta" in capsys.readouterr().err


def test_pdf_salida_a_carpeta_existente_exit_2(tmp_path, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    carpeta = tmp_path / "salida_dir"
    carpeta.mkdir()
    codigo = main(["pdf", str(ruta), "-o", str(carpeta)] + _args_basicos(tmp_path))
    assert codigo == 2
    assert "es una carpeta" in capsys.readouterr().err


def test_pdf_entrada_no_soportada_exit_2(tmp_path, capsys):
    ruta = tmp_path / "notas.txt"
    ruta.write_text("no soy un documento", encoding="utf-8")
    codigo = main(["pdf", str(ruta)] + _args_basicos(tmp_path))
    assert codigo == 2
    assert "acepta .pdf o una imagen" in capsys.readouterr().err


def test_pdf_acepta_imagen_y_usa_sufijo_buscable(tmp_path, monkeypatch, capsys):
    """Una imagen es entrada válida de 'legere pdf' (el PDF base sale de ella)."""
    ruta = tmp_path / "escaneo.png"
    Image.new("RGB", (200, 100), "white").save(ruta)
    llamadas: list = []
    _instalar_pdf_buscable_falso(monkeypatch, llamadas)

    class LegereFalso:  # la imagen exigiría modelos ONNX: se simula el motor
        def __init__(self, **_kw): ...

        def pdf_buscable(self, ruta_doc, salida, modo="fiel", mrc_lite=False,
                         pdfa=False, password=None, hotwords=None):
            documento = Documento(
                paginas=[Pagina(indice=0, ancho=200, alto=100, lineas=[],
                                transformacion=Transformacion())],
                ruta=str(ruta_doc), version_pipeline="test")
            modulo = importlib.import_module("legereocr.salidas.pdf_buscable")
            modulo.pdf_buscable(documento, str(ruta_doc), str(salida), pdfa=pdfa)
            return documento

    monkeypatch.setattr("legereocr.cli.Legere", LegereFalso)
    assert main(["pdf", str(ruta)] + _args_basicos(tmp_path)) == 0
    assert llamadas[0][1] == str(ruta)
    assert llamadas[0][2] == str(tmp_path / "escaneo_buscable.pdf")
    assert capsys.readouterr().out.strip() == str(tmp_path / "escaneo_buscable.pdf")


# ------------------------------ layout ------------------------------

def test_layout_imprime_la_proyeccion(tmp_path, monkeypatch, capsys):
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    recibidos: list = []

    def falso_layout(documento):
        recibidos.append(documento)
        return "LAYOUT-CENTINELA"

    modulo = importlib.import_module("legereocr.salidas.layout_texto")
    monkeypatch.setattr(modulo, "layout_texto", falso_layout)
    assert main(["layout", str(ruta)] + _args_basicos(tmp_path)) == 0
    assert "LAYOUT-CENTINELA" in capsys.readouterr().out
    assert isinstance(recibidos[0], Documento) and recibidos[0].paginas


# ------------------------------ subprocess (empaquetado real) ------------------------------

def test_texto_via_subprocess_utf8(tmp_path):
    """``python -m legereocr.cli`` end-to-end: exit 0 y stdout UTF-8 de verdad."""
    ruta = _pdf_nativo(tmp_path / "contrato.pdf", TEXTOS_PAGINAS[:1])
    resultado = subprocess.run(
        [sys.executable, "-m", "legereocr.cli", "texto", str(ruta),
         "--perfil", "minimo", "--modelos", str(tmp_path / "sin_modelos")],
        capture_output=True, cwd=RAIZ, timeout=180)
    assert resultado.returncode == 0, resultado.stderr.decode("utf-8", "replace")
    salida = resultado.stdout.decode("utf-8")
    assert "Cláusula primera" in salida and "contratista" in salida


def test_uso_invalido_via_subprocess_exit_2(tmp_path):
    resultado = subprocess.run(
        [sys.executable, "-m", "legereocr.cli", "texto", "x.pdf", "--paginas", "abc"],
        capture_output=True, cwd=RAIZ, timeout=180)
    assert resultado.returncode == 2
    assert "inválida" in resultado.stderr.decode("utf-8", "replace")


def test_lote_escribe_un_json_por_archivo_y_aisla_errores(tmp_path, monkeypatch, capsys):
    import json as _json
    from PIL import Image
    from legereocr import cli

    ok = tmp_path / "a.png"
    Image.new("RGB", (80, 40), "white").save(ok)
    malo = tmp_path / "no_existe.png"
    salida = tmp_path / "out"

    class _Doc:
        paginas = []
        ruta = "x"
        version_pipeline = "t"

    class _Res:
        def __init__(self, ruta, error=None):
            self.ruta, self.error = ruta, error
            self.documento = None if error else _Doc()
            self.ok = error is None

    class _Legere:
        def iterar_lote(self, rutas, **kw):
            for r in rutas:
                yield _Res(r, RuntimeError("roto") if "no_existe" in r else None)

        def cerrar(self):
            pass

    monkeypatch.setattr(cli, "_crear_legere", lambda args: _Legere())
    monkeypatch.setattr(cli, "_documento_json", lambda d: {"paginas": []})
    codigo = cli.main(["lote", str(ok), str(malo), "-s", str(salida)])
    assert codigo == 1
    assert _json.loads((salida / "a.json").read_text(encoding="utf-8")) == {"paginas": []}
    assert not (salida / "no_existe.json").exists()
    assert "no_existe" in capsys.readouterr().err


def test_info_dice_por_que_eligio_el_perfil(capsys):
    assert main(["info"]) == 0
    assert "Por qué:          auto → " in capsys.readouterr().out
