"""Recorte único por caja entre ``partir_en_reglas`` y el reconocedor."""
import numpy as np


def test_memo_recortes_recorta_una_vez_por_caja():
    from legereocr.motores.recorte import MemoRecortes
    llamadas = []

    def recortar(img, caja):
        llamadas.append(1)
        return np.zeros((4, 4, 3), np.uint8)

    memo = MemoRecortes(recortar)
    caja = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], np.float32)
    a = memo(None, caja)
    assert memo.recortar(None, caja.copy()) is a and len(llamadas) == 1
    otra = caja + 1
    memo.recortar(None, otra)
    assert len(llamadas) == 2
