"""Pruebas del módulo opcional de fórmulas (sin modelos reales: pesos y layout sintéticos)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from legereocr.formulas import MAX_FORMULAS_PAGINA, extraer_formulas
from legereocr.formulas.pesos import CAPAS, DecodificadorNumpy
from legereocr.formulas.reconocedor import ReconocedorFormulas, _bytes_a_unicode
from legereocr.salidas.estructura import estructura_pagina
from legereocr.salidas.markdown import markdown_pagina
from legereocr.tipos import Formula, Linea, Pagina, Transformacion


class _Region:
    def __init__(self, clase, caja, confianza=0.9):
        self.clase, self.caja, self.confianza = clase, caja, confianza


class _Detector:
    def __init__(self, regiones):
        self.regiones_dev = regiones
        self.llamadas = 0

    def regiones(self, imagen, umbral):
        self.llamadas += 1
        return self.regiones_dev


class _Reconocedor:
    def __init__(self, respuesta=("x ^ { 2 }", 0.9)):
        self.llamadas = 0
        self.formas = []
        self.respuesta = respuesta

    def reconocer(self, recorte, modo="relleno"):
        self.llamadas += 1
        self.formas.append(recorte.shape)
        return self.respuesta


def _imagen():
    return np.full((400, 600, 3), 255, np.uint8)


def test_pagina_sin_formulas_no_toca_el_reconocedor():
    det = _Detector([_Region("text", (10, 10, 300, 40)), _Region("table", (10, 60, 300, 200))])
    rec = _Reconocedor()
    assert extraer_formulas(_imagen(), det, rec) == []
    assert det.llamadas == 1 and rec.llamadas == 0


def test_reconoce_solo_regiones_formula_en_orden_de_lectura():
    det = _Detector([_Region("formula", (100, 200, 400, 260)), _Region("text", (10, 10, 300, 40)),
                     _Region("formula", (100, 50, 400, 110))])
    rec = _Reconocedor()
    fs = extraer_formulas(_imagen(), det, rec)
    assert rec.llamadas == 2
    assert [f.caja[1] for f in fs] == [50.0, 200.0]
    assert all(isinstance(f, Formula) and f.latex == "x ^ { 2 }" for f in fs)
    # el recorte lleva un margen alrededor de la caja
    assert rec.formas[0][0] > 60 and rec.formas[0][1] > 300


def test_descarta_regiones_diminutas_vacias_y_poco_confiables():
    det = _Detector([_Region("formula", (10, 10, 14, 14)), _Region("formula", (50, 50, 300, 100))])
    rec = _Reconocedor()
    assert len(extraer_formulas(_imagen(), det, rec)) == 1 and rec.llamadas == 1   # la diminuta ni se lee
    assert extraer_formulas(_imagen(), det, _Reconocedor(("", 0.9))) == []          # latex vacío
    assert extraer_formulas(_imagen(), det, _Reconocedor(("a", 0.2)), conf_min=0.5) == []


def test_tope_de_formulas_por_pagina():
    regiones = [_Region("formula", (10, 2 * i, 200, 2 * i + 12)) for i in range(MAX_FORMULAS_PAGINA + 20)]
    rec = _Reconocedor()
    extraer_formulas(np.full((2000, 600, 3), 255, np.uint8), _Detector(regiones), rec)
    assert rec.llamadas == MAX_FORMULAS_PAGINA


def _pagina(formulas, lineas=()):
    return Pagina(indice=0, ancho=600, alto=400, lineas=list(lineas), transformacion=Transformacion(),
                  formulas=list(formulas))


def _linea(texto, y):
    return Linea(texto=texto, caja=(50, y, 400, y + 20), confianza=0.99, palabras=[])


def test_markdown_emite_bloque_y_calla_el_texto_de_su_region():
    pag = _pagina([Formula("\\frac{a}{b}", (40, 100, 420, 150), 0.9)],
                  [_linea("Texto antes", 40), _linea("ruido de formula", 110), _linea("Texto despues", 200)])
    md = markdown_pagina(pag)
    assert "$$\n\\frac{a}{b}\n$$" in md
    assert "ruido de formula" not in md
    assert md.index("Texto antes") < md.index("$$") < md.index("Texto despues")


def test_markdown_neutraliza_marcado_activo_en_el_latex():
    pag = _pagina([Formula("a < b > c <script>x</script> [y](javascript:z) $ \n\n 1", (0, 0, 10, 10), 0.9)])
    md = markdown_pagina(pag)
    assert "<" not in md and ">" not in md
    assert "](" not in md
    assert md.count("$$") == 2 and "\n\n" not in md.split("$$")[1]


def test_json_canonico_y_estructura_traen_la_formula():
    pag = _pagina([Formula("E = m c ^ { 2 }", (1, 2, 30, 40), 0.87)])
    est = estructura_pagina(pag)
    assert est["formulas"] == [{"tipo": "formula", "caja": [1.0, 2.0, 30.0, 40.0],
                                "latex": "E = m c ^ { 2 }", "confianza": 0.87}]
    assert "formulas" not in estructura_pagina(_pagina([]))     # sin fórmulas la salida no cambia
    from dataclasses import asdict
    assert asdict(pag)["formulas"][0]["latex"] == "E = m c ^ { 2 }"


def test_pagina_sin_pedir_formulas_tiene_lista_vacia():
    assert Pagina(0, 1, 1, [], Transformacion()).formulas == []


def test_decodifica_bpe_a_nivel_de_bytes(tmp_path):
    b2u = _bytes_a_unicode()
    codificar = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))   # noqa: E731
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4,
             codificar("\\frac"): 5, codificar(" {"): 6, codificar("α"): 7}
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": []}))
    r = ReconocedorFormulas(tmp_path)
    r._tokens = [""] * 8
    for t, i in vocab.items():
        r._tokens[i] = t
    assert r._texto([5, 6, 7, 2, 1]) == "\\frac {α"          # ids especiales (<=4) se ignoran


def test_preparar_da_tensor_normalizado_384():
    barra = np.zeros((50, 200, 3), np.uint8)
    for modo in ("relleno", "estirar"):
        x = ReconocedorFormulas.preparar(barra, modo)
        assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
        assert -1.001 <= x.min() and x.max() <= 1.001
    # con relleno, las franjas de arriba/abajo son papel blanco (=+1)
    assert ReconocedorFormulas.preparar(barra, "relleno")[0, 0, 0, 0] == pytest.approx(1.0)


def test_detecta_bucle_degenerado():
    assert ReconocedorFormulas._repite([1, 7] + [5, 6] * 6)
    assert ReconocedorFormulas._repite([1] + [9] * 14)
    assert not ReconocedorFormulas._repite([1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])


def _pesos_sinteticos(ruta, d=64, ffn=128, vocab=30, mem_d=48, pos=40, semilla=0):
    rng = np.random.default_rng(semilla)
    f = lambda *s: (rng.normal(size=s) * 0.2).astype(np.float32)   # noqa: E731
    p = {"decoder.model.decoder.embed_tokens.weight": f(vocab, d),
         "decoder.model.decoder.embed_positions.weight": f(pos, d),
         "decoder.model.decoder.layernorm_embedding.weight": 1 + f(d),
         "decoder.model.decoder.layernorm_embedding.bias": f(d), "salida.w": f(d, vocab)}
    for i in range(CAPAS):
        pre = f"decoder.model.decoder.layers.{i}."
        for mod, (entra, sale) in {"self_attn.q_proj": (d, d), "self_attn.k_proj": (d, d),
                                   "self_attn.v_proj": (d, d), "self_attn.out_proj": (d, d),
                                   "encoder_attn.q_proj": (d, d), "encoder_attn.k_proj": (mem_d, d),
                                   "encoder_attn.v_proj": (mem_d, d), "encoder_attn.out_proj": (d, d),
                                   "fc1": (d, ffn), "fc2": (ffn, d)}.items():
            p[pre + mod + ".w"] = f(entra, sale)
            p[pre + mod + ".bias"] = f(sale)
        for ln in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
            p[pre + ln + ".weight"] = 1 + f(d)
            p[pre + ln + ".bias"] = f(d)
    np.savez(ruta, **p)
    return mem_d


def test_decodificador_con_grafo_onnx_equivale_al_de_numpy(tmp_path):
    pytest.importorskip("onnx")
    from legereocr.formulas.pesos import DecodificadorOrt, construir_grafo_paso

    npz, onnx_paso = tmp_path / "w.npz", tmp_path / "paso.onnx"
    mem_d = _pesos_sinteticos(npz)
    construir_grafo_paso(npz, onnx_paso)
    a, b = DecodificadorNumpy(npz), DecodificadorOrt(npz, onnx_paso)
    memoria = np.random.default_rng(3).normal(size=(1, 20, mem_d)).astype(np.float32)
    ea, eb = a.iniciar(memoria), b.iniciar(memoria)
    token = 1
    for _ in range(12):
        la, lb = a.paso(token, ea), b.paso(token, eb)
        assert np.abs(la - lb).max() < 1e-3
        token = int(la.argmax())


def test_compuerta_v3_no_corre_v3_sin_formula_en_s():
    from legereocr.formulas import _CompuertaV3
    s_vacio, v3 = _Detector([_Region("text", (1, 1, 50, 50))]), _Detector([_Region("display_formula", (1, 1, 50, 50))])
    assert _CompuertaV3(s_vacio, v3).regiones(_imagen(), 0.4) == [] and v3.llamadas == 0
    s_con = _Detector([_Region("formula", (1, 1, 50, 50), 0.12)])
    assert len(_CompuertaV3(s_con, v3).regiones(_imagen(), 0.4)) == 1 and v3.llamadas == 1


def test_extraer_con_clase_de_v3():
    det = _Detector([_Region("display_formula", (50, 50, 300, 100)), _Region("formula", (50, 150, 300, 200))])
    rec = _Reconocedor()
    assert len(extraer_formulas(_imagen(), det, rec, clase="display_formula")) == 1


def test_layout_elegido(monkeypatch):
    from legereocr.formulas import layout_elegido
    monkeypatch.delenv("LEGERE_FORMULAS_LAYOUT", raising=False)
    assert layout_elegido() == "auto" and layout_elegido("S") == "s"
    monkeypatch.setenv("LEGERE_FORMULAS_LAYOUT", "v3")
    assert layout_elegido() == "v3" and layout_elegido("s") == "s"
    with pytest.raises(ValueError):
        layout_elegido("otro")
