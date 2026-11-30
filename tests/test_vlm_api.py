"""Arnés benchmark/comparativa/vlm_api: métricas, caché, reintento ante 429, tope de gasto y modo simulado (sin red real)."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

AQUI = Path(__file__).resolve().parents[1] / "benchmark" / "comparativa" / "vlm_api"
# otro arnés (benchmark/word_excel) también tiene un ``comun``: en la suite entera ganaba el primero importado
_previos = {m: sys.modules.pop(m) for m in ("comun", "correr") if m in sys.modules}
sys.path.insert(0, str(AQUI))
try:
    import comun  # noqa: E402
    import correr  # noqa: E402
finally:
    sys.path.remove(str(AQUI))
    for _m in ("comun", "correr"):
        sys.modules.pop(_m, None)
    sys.modules.update(_previos)

CLAVE_FALSA = "clave-de-prueba-123"


def test_f1_cord_y_aplanar():
    gt = comun.aplanar({"menu": [{"nm": "CAFE", "price": "10.000"}, {"nm": "TE", "price": "5.000"}],
                        "total": {"total_price": "15.000"}})
    assert ("/menu/nm", "CAFE") in gt and len(gt) == 5
    perfecto = comun.f1_cord(gt, {"menu": [{"nm": "te", "price": "5.000"}, {"nm": "CAFE", "price": "10.000"}],
                                  "total": {"total_price": "15.000"}})
    assert perfecto["estricto"]["f1"] == 1.0
    inventa = comun.f1_cord(gt, {"total": {"total_price": "99.000"}})
    assert inventa["laxo"]["f1"] == 0.0
    assert comun.f1_cord(gt, None)["estricto"]["f1"] == 0.0


def test_f1_pares_y_json():
    gt = [("Nombre", "Ana Pérez"), ("Fecha", "01/02/2020")]
    pred = comun.pares_de_salida(comun.extraer_json('```json\n{"pares":[{"key":"nombre:","value":"Ana Perez"},'
                                                    '{"key":"Fecha","value":"otra"}]}\n```'))
    assert len(pred) == 2
    assert comun.f1_pares(gt, pred, 1.0)["f1"] == 0.0           # "Pérez" vs "Perez" no es exacto
    assert comun.f1_pares(gt, pred, 0.8)["f1"] == pytest.approx(0.5)
    assert comun.extraer_json("sin json") is None


def test_cer_invento_y_bootstrap():
    assert comun.cer("hola mundo", "hola  mundo") == 0.0
    inv, n = comun.tasa_invento_palabras("hola mundo falso", {"hola", "mundo"})
    assert (inv, n) == (1, 3)
    ic = comun.ic95_pareado([0.1] * 20, [0.3] * 20)
    assert ic["signif"] and ic["dif"] == pytest.approx(-0.2)
    assert comun.percentil([1, 2, 3, 4, 5], 0.5) == 3


def test_prompt_mismo_salvo_modalidad():
    a = comun.prompt("T2", "cord", "imagen")
    b = comun.prompt("T2", "cord", "texto", "TICKET")
    cola_a = a.split(comun.MODALIDAD["imagen"])[1]
    cola_b = b.split(comun.MODALIDAD["texto"])[1].split(comun.PREFIJO_OCR)[0]
    assert cola_a == cola_b and "{{" not in a
    assert "TICKET" in b and "<ocr>" not in a


class _Falso(BaseHTTPRequestHandler):
    llamadas = 0

    def do_POST(self):                                   # noqa: N802
        _Falso.llamadas += 1
        n = int(self.headers["Content-Length"])
        cuerpo = json.loads(self.rfile.read(n))
        assert self.headers["Authorization"] == f"Bearer {CLAVE_FALSA}" and cuerpo["temperature"] == 0
        if _Falso.llamadas == 1:                         # el primer intento recibe 429
            self.send_response(429)
            self.send_header("Retry-After", "0")
            self.end_headers()
            return
        out = json.dumps({"choices": [{"message": {"content": "texto"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):                           # sin ruido
        pass


@pytest.fixture
def trabajo(tmp_path):
    items = []
    for i in range(3):
        ident = f"omni{i:03d}"
        items.append({"id": ident, "tarea": "T1", "banco": "omni", "idioma": "en", "img": f"img/{ident}.png",
                      "vlm": f"vlm/{ident}.jpg", "w": 100, "h": 100, "w_vlm": 100, "h_vlm": 100})
        for carpeta, nombre, contenido in (("ocr", ident + ".json", {"plano": "a", "md": "md", "lay": "l", "seg": 1.0}),
                                           ("verdad", ident + ".json", {"texto": "abc", "todo": "abc"})):
            (tmp_path / carpeta).mkdir(exist_ok=True)
            (tmp_path / carpeta / nombre).write_text(json.dumps(contenido), encoding="utf8")
    (tmp_path / "manifiesto.json").write_text(json.dumps(items), encoding="utf8")
    return tmp_path, items


def test_reintento_cache_y_tope(trabajo):
    t, items = trabajo
    srv = HTTPServer(("127.0.0.1", 0), _Falso)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    creds = {"dashscope": (CLAVE_FALSA, f"http://127.0.0.1:{srv.server_port}/v1")}
    gasto, errores = correr.Gasto(t, 0.5), []
    try:
        assert correr.trabajar(t, items[0], "b_legere_qwen37", creds, gasto, errores) == "ok"
        assert _Falso.llamadas == 2                      # 429 y reintento
        reg = json.loads((t / "cache" / "b_legere_qwen37" / "omni000.json").read_text(encoding="utf8"))
        assert reg["usd"] == pytest.approx(0.40 + 0.16) and CLAVE_FALSA not in json.dumps(reg)
        assert correr.trabajar(t, items[0], "b_legere_qwen37", creds, gasto, errores) == "cache"
        assert _Falso.llamadas == 2                      # la caché evita pagar dos veces
        with pytest.raises(correr.TopeAlcanzado):        # 0.56 USD gastados >= tope 0.5
            correr.trabajar(t, items[1], "b_legere_qwen37", creds, gasto, errores)
        assert correr.Gasto(t, 15.0).total == pytest.approx(0.56)   # el acumulado se reconstruye de la caché
    finally:
        srv.shutdown()


def test_simular_sin_red(trabajo, monkeypatch):
    t, items = trabajo
    monkeypatch.delenv("VLM_TOKENIZADORES", raising=False)
    r = correr.simular(t, items, comun.PILAS_API)
    assert set(r["pilas"]) == set(comun.PILAS_API) and r["total_usd"] > 0 and not r["tokens_exactos"]
    assert r["pilas"]["d_vl_plus"]["entrada"] > 0 and r["pilas"]["d_vl_plus"]["paginas"] == 3


def test_env_vacio_cuenta_como_ausente(tmp_path, monkeypatch):
    f = tmp_path / "llm.env"
    f.write_text("DASHSCOPE_API_KEY=\nDASHSCOPE_BASE_URL=http://x\nMIMO_API_KEY='k'\nMIMO_BASE_URL=http://y\n", encoding="utf8")
    monkeypatch.setenv("VLM_ENV", str(f))
    assert set(correr.proveedores_listos(correr.cargar_env())) == {"mimo"}
