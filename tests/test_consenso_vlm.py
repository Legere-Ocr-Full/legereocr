"""Consenso rec + VLM: servidor falso local, sin modelos ni red externa. Datos sintéticos."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from legereocr.consenso import vlm as V
from legereocr.tipos import Linea, Pagina, Transformacion


def _linea(texto, y, orden):
    return Linea(texto=texto, caja=(10, y, 400, y + 30), confianza=0.97, palabras=[], orden=orden)


def _pagina(textos, n_dudosas=0):
    lineas = [_linea(t, 40 * i + 10, i) for i, t in enumerate(textos)]
    return Pagina(indice=0, ancho=500, alto=40 * len(textos) + 40, lineas=lineas, transformacion=Transformacion(),
                  diagnostico={"n_dudosas": n_dudosas})


def _imagen(pagina):
    return np.full((pagina.alto, pagina.ancho, 3), 255, np.uint8)


@pytest.fixture
def servidor():
    estado = {"respuestas": [], "llamadas": 0, "modo": "ok"}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            estado["llamadas"] += 1
            if estado["modo"] == "500":
                self.send_response(500)
                self.end_headers()
                return
            if estado["modo"] == "basura":
                cuerpo = b"no es json"
            else:
                txt = estado["respuestas"].pop(0)
                cuerpo = json.dumps({"choices": [{"message": {"content": txt}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    estado["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield estado
    srv.shutdown()


def test_apagado_no_toca_ni_importa_pesado():
    pg = _pagina(["Valor 1,234,567.00"])
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), None)
    assert p2 is pg and not inf.activo
    codigo = ("import sys, legereocr; antes = set(sys.modules); import legereocr.consenso;"
              "nuevos = set(sys.modules) - antes;"
              "assert not {'cv2', 'numpy', 'onnxruntime'} & nuevos, nuevos")
    r = subprocess.run([sys.executable, "-I", "-c", codigo], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_env_activa_y_cero_apaga(monkeypatch):
    monkeypatch.setenv("LEGERE_VLM", "http://127.0.0.1:9")
    assert V.url_vlm() == "http://127.0.0.1:9"
    assert V.url_vlm(False) is None
    monkeypatch.setenv("LEGERE_VLM", "0")
    assert V.url_vlm() is None


def test_solo_localhost():
    with pytest.raises(ValueError):
        V.ClienteVLM("http://ejemplo.invalid:8000")
    V.ClienteVLM("http://ejemplo.invalid:8000", permitir_remoto=True)
    with pytest.raises(ValueError):
        V.ClienteVLM("file:///etc/passwd")
    pg = _pagina(["Valor 1,234,567.00"])
    _, inf = V.aplicar_consenso(pg, _imagen(pg), "http://ejemplo.invalid:8000")
    assert inf.avisos and inf.n_recortes == 0


def test_limpiar_latex_y_campos():
    assert V.limpiar_vlm(r"$ \text{*****}1,145,662.00") == "*****1,145,662.00"
    tipos = {t for t, _, _ in V.campos_criticos("Fecha 12/03/2025 monto 1,145,662.00 ref AB-12345 serie 8901234")}
    assert tipos == {"fecha", "monto", "codigo", "cifra"}
    assert V.campos_criticos("hola mundo sin cifras") == []


def test_acuerdo_no_cambia_nada(servidor):
    pg = _pagina(["Total 1,234,567.00", "texto sin campos"])
    servidor["respuestas"] = ["Total $1,234,567.00"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert servidor["llamadas"] == 1 and inf.n_recortes == 1 and inf.n_discrepancias == 0
    assert [l.texto for l in p2.lineas] == [l.texto for l in pg.lineas]
    assert p2.diagnostico["n_dudosas"] == 0


def test_discrepancia_no_quita_texto_y_publica_alternativa(servidor):
    pg = _pagina(["Total 1,234,567.00", "otra linea", "Pagado 2,000.00"])
    servidor["respuestas"] = ["Total 1,234,587.00", "Pagado 2,000.00"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_discrepancias == 1 and inf.n_reemplazos == 0
    assert p2.diagnostico["n_dudosas"] == 0                        # NO pasa a dudosa: el texto plano no pierde nada
    assert [l.texto for l in p2.lineas] == [l.texto for l in pg.lineas]
    assert [l.orden for l in p2.lineas] == [0, 1, 2]
    alt = p2.diagnostico["consenso_vlm"]["discrepancias"][0]
    assert "1,234,587.00" in alt["vlm"] and alt["reemplazado"] is False
    assert alt["indice"] == 0 and alt["orden"] == 0 and alt["rec"] == "Total 1,234,567.00"
    assert alt["campos_vlm"] == ["1,234,587.00"] and len(alt["caja"]) == 4
    json.dumps(p2.diagnostico)                                     # viaja en el JSON


@pytest.mark.parametrize("rec,vlm", [
    ("Total 1,234,567.00", "Total 1.234.567,00"),                  # separadores de miles/decimal
    ("Total 1,234,567.00", "TOTAL: $1 234 567.00"),                # espacios, mayúsculas, símbolo
    ("Ref AB-12345 ok", "Ref ab12345 ok"),                         # guion y mayúsculas
    ("Cuenta 12345678 y 87654321", "Cuenta 87654321 y 12345678"),  # otro orden
])
def test_artefactos_de_comparacion_no_son_discrepancia(servidor, rec, vlm):
    pg = _pagina([rec])
    servidor["respuestas"] = [vlm]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_recortes == 1 and inf.n_discrepancias == 0


def test_reemplaza_solo_si_forma_invalida_y_vlm_valida(servidor):
    pg = _pagina(["Expedida 32/13/2025 hoy"])
    servidor["respuestas"] = ["Expedida 02/03/2025 hoy"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_reemplazos == 1 and p2.diagnostico["n_dudosas"] == 0
    assert p2.lineas[0].texto == "Expedida 02/03/2025 hoy"
    # ambas válidas y distintas: nunca se reemplaza
    pg = _pagina(["Expedida 02/03/2025 hoy"])
    servidor["respuestas"] = ["Expedida 05/03/2025 hoy"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_reemplazos == 0 and p2.diagnostico["n_dudosas"] == 0 and inf.n_discrepancias == 1
    # sin reemplazo habilitado
    pg = _pagina(["Expedida 32/13/2025 hoy"])
    servidor["respuestas"] = ["Expedida 02/03/2025 hoy"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"], reemplazar=False)
    assert inf.n_reemplazos == 0 and inf.n_discrepancias == 1


def test_servicio_caido_o_basura_sigue_sin_consenso(servidor):
    pg = _pagina(["Total 1,234,567.00", "Otro 9,999.00"])
    for modo in ("500", "basura"):
        servidor["modo"], servidor["llamadas"] = modo, 0
        p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
        assert servidor["llamadas"] == 1                       # corta al primer fallo
        assert inf.avisos and inf.n_discrepancias == 0
        assert [l.texto for l in p2.lineas] == [l.texto for l in pg.lineas]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), "http://127.0.0.1:9", timeout=1)   # puerto cerrado
    assert inf.avisos


def test_limites_de_recortes(servidor):
    textos = [f"Total {i}1,234,567.00" for i in range(5)]
    pg = _pagina(textos)
    servidor["respuestas"] = [t for t in textos]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"], max_recortes=2)
    assert inf.n_recortes == 2 and any("presupuesto" in a for a in inf.avisos)
    # caja hostil/ínfima: se omite sin llamar
    pg2 = _pagina(["Total 1,234,567.00"])
    pg2.lineas[0] = Linea(texto="Total 1,234,567.00", caja=(0, 0, 3, 3), confianza=.9, palabras=[], orden=0)
    servidor["llamadas"] = 0
    V.aplicar_consenso(pg2, _imagen(pg2), servidor["url"])
    assert servidor["llamadas"] == 0
    pg2.lineas[0] = Linea(texto="Total 1,234,567.00", caja=(0, 0, float("nan"), 30), confianza=.9, palabras=[], orden=0)
    V.aplicar_consenso(pg2, _imagen(pg2), servidor["url"])
    assert servidor["llamadas"] == 0


def test_lineas_ya_dudosas_no_gastan_vlm(servidor):
    pg = _pagina(["Total 1,234,567.00", "Dudosa 7,654,321.00"], n_dudosas=1)
    servidor["respuestas"] = ["Total 1,234,567.00"]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_recortes == 1


def test_fecha_con_letras_se_reemplaza_por_la_del_vlm(servidor):
    pg = _pagina(["EXPEDICION 27/A4/2226"])
    servidor["respuestas"] = ["EXPEDICION 27/04/2026"]
    p2, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"])
    assert inf.n_reemplazos == 1 and p2.lineas[0].texto == "EXPEDICION 27/04/2026"


def test_presupuesto_prioriza_montos_y_valores_de_campos(servidor, monkeypatch):
    textos = ["Ref AB-12345 uno", "Fecha 12/03/2025", "Total 1,234,567.00", "Serie 8901234"]
    pg = _pagina(textos)
    servidor["respuestas"] = ["Total 1,234,567.00", "Fecha 12/03/2025"]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"], max_recortes=2)
    assert inf.n_recortes == 2 and inf.n_discrepancias == 0       # monto y fecha antes que código y cifra
    # un valor de la capa relacional pasa por delante del monto
    from legereocr.tipos import Campo
    pg.campos = [Campo("Serie", "8901234", (0, 0, 1, 1), (10, 40 * 3 + 10, 400, 40 * 3 + 40), 0.9)]
    servidor["respuestas"] = ["Serie 8901234", "Total 1,234,567.00"]
    servidor["llamadas"] = 0
    V.aplicar_consenso(pg, _imagen(pg), servidor["url"], max_recortes=1)
    assert servidor["llamadas"] == 1 and servidor["respuestas"] == ["Total 1,234,567.00"]
    monkeypatch.setenv("LEGERE_VLM_MAX", "3")
    assert V.tope_recortes() == 3 and V.tope_recortes(5) == 5
    monkeypatch.setenv("LEGERE_VLM_MAX", "x")
    assert V.tope_recortes() == V.MAX_RECORTES


def test_cableado_cli_y_api():
    from legereocr.cli import construir_parser
    args = construir_parser().parse_args(["ocr", "a.pdf", "--vlm", "http://127.0.0.1:8460"])
    assert args.vlm == "http://127.0.0.1:8460"
    assert construir_parser().parse_args(["ocr", "a.pdf"]).vlm is None
    import inspect
    from legereocr import Legere
    assert "vlm" in inspect.signature(Legere.__init__).parameters


def test_id_largo_con_letras_confundibles_sube_en_la_cola(servidor):
    textos = ["Ref AB-12345 uno", "Serie 8901234", "id AQQkADAwATYOMDABLThiMjgtM2NI99"]
    pg = _pagina(textos)
    servidor["respuestas"] = ["id AQQkADAwATY0MDABLThiMjgtM2NI99"]
    _, inf = V.aplicar_consenso(pg, _imagen(pg), servidor["url"], max_recortes=1)
    assert inf.n_recortes == 1 and inf.n_discrepancias == 1          # el O/0 real se detecta y se publica
    assert inf.discrepancias[0].indice == 2
