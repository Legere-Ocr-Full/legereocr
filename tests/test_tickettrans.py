"""PDF transcrito de tickets en foto: fondo fuera del papel, tamano de renglones sueltos y falsos superindices."""
import cv2
import numpy as np

from legereocr.salidas.figuras_doc import caja_fuera_del_papel, casco_papel
from legereocr.salidas.pdf_transcrito import (_alinear_trozos_sueltos, _sin_fondo_de_foto, _topes_de_fuente)
from legereocr.tipos import Linea


def _ln(texto, caja):
    return Linea(texto=texto, caja=tuple(float(v) for v in caja), confianza=0.9, palabras=[])


def _foto_con_mesa():
    """Papel claro en el centro (columnas 150-450) y mesa clara y SATURADA (madera) a los lados."""
    img = np.zeros((600, 600, 3), np.uint8)
    img[:] = (40, 150, 215)                       # BGR: ocre claro y saturado
    img[:, 150:450] = (235, 232, 230)             # papel
    img[300:310, 200:400] = (30, 30, 30)          # una linea de tinta
    return img


def test_casco_papel_separa_una_mesa_clara_y_saturada(monkeypatch):
    monkeypatch.setenv("LEGERE_PAPEL_CROMA", "1")
    papel = casco_papel(_foto_con_mesa())
    assert papel is not None
    assert caja_fuera_del_papel((0, 0, 140, 600), papel)
    assert caja_fuera_del_papel((460, 0, 600, 600), papel)
    assert not caja_fuera_del_papel((160, 50, 440, 550), papel)


def test_casco_papel_sin_mesa_devuelve_none():
    assert casco_papel(np.full((300, 300, 3), 240, np.uint8)) is None


def test_sin_fondo_de_foto_deja_blanco_lo_de_fuera_y_respeta_el_papel(monkeypatch):
    monkeypatch.setenv("LEGERE_PAPEL_FUERA", "1")
    monkeypatch.setenv("LEGERE_PAPEL_CROMA", "1")
    img = _foto_con_mesa()
    sal = _sin_fondo_de_foto(img)
    assert sal is not img
    assert (sal[:, :100] == 255).all() and (sal[:, 500:] == 255).all()
    assert (sal[300:310, 220:380] == 30).all()      # la tinta del papel queda intacta
    plana = np.full((200, 200, 3), 250, np.uint8)
    assert _sin_fondo_de_foto(plana) is plana       # un escaneo no se toca


def test_sin_fondo_de_foto_esta_apagado_por_defecto(monkeypatch):
    monkeypatch.delenv("LEGERE_PAPEL_FUERA", raising=False)
    img = _foto_con_mesa()
    assert _sin_fondo_de_foto(img) is img


def test_trozo_suelto_de_la_misma_fila_no_acota_la_letra(monkeypatch):
    monkeypatch.setenv("LEGERE_TOPE_MISMA_FILA", "1")
    renglon = _ln("Bac Egg Ch Bis", (302, 880, 705, 937))
    suelto = _ln(";", (310, 892, 330, 925))          # el «1» de cantidad, mal leido, en la MISMA fila
    otra = _ln("1 L Sprite", (301, 935, 503, 990))
    topes = _topes_de_fuente([renglon, suelto, otra], 0.5)
    assert topes[id(renglon)] >= 0.5 * 55 * 0.9      # antes el suelto lo dejaba en ~0


def test_digito_de_cantidad_se_alinea_por_linea_base(monkeypatch):
    monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", "1")
    vecina = _ln("Egg Cheese Biscuit", (295, 987, 668, 1044))     # base sin descendentes ~1033 (trae «gg»)
    uno = _ln("1", (259, 993, 275, 1033))                         # su borde inferior es la base de la vecina
    orig = {}
    sal, alineadas = _alinear_trozos_sueltos([vecina, uno], orig)
    assert sal[1].caja[1:4:2] == (987.0, 1044.0) and id(sal[1]) in alineadas
    assert sal[1].caja[0] == 259.0 and sal[1].caja[2] == 275.0     # conserva su ancho
    assert orig[id(sal[1])] == uno.caja
    elevado = _ln("1", (259, 950, 275, 985))                       # claramente por encima: superindice de verdad
    sal2, alineadas2 = _alinear_trozos_sueltos([vecina, elevado])
    assert sal2[1].caja == elevado.caja and not alineadas2


def test_subindice_y_llamada_de_nota_no_se_aplanan(monkeypatch):
    monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", "1")
    vecina = _ln("Resultado del ensayo", (200, 300, 700, 344))     # sin descendentes: base = 344
    sub = _ln("2", (720, 330, 740, 356))                           # base 12 px mas abajo: subindice
    nota = _ln("3", (720, 300, 740, 330))                          # base 14 px mas arriba: llamada de nota
    for t in (sub, nota):
        sal, alineadas = _alinear_trozos_sueltos([vecina, t])
        assert sal[1].caja == t.caja and not alineadas


def test_trozo_no_se_alinea_con_un_renglon_torcido_ni_si_crece_demasiado(monkeypatch):
    monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", "1")
    normales = [_ln("Renglon normal numero %d" % k, (100, 100 + 60 * k, 600, 140 + 60 * k)) for k in range(5)]
    torcido = _ln("Renglon torcido y enorme", (700, 300, 1300, 460))      # 160 de alto vs mediana 40
    trozo = _ln("535", (1320, 420, 1380, 460))
    sal, alineadas = _alinear_trozos_sueltos(normales + [torcido, trozo])
    assert not alineadas
    vecina = _ln("Abc def", (300, 100, 700, 200))                          # 100 de alto frente a 30: crece 3.3x
    chico = _ln("1", (260, 170, 276, 200))
    assert not _alinear_trozos_sueltos([vecina, chico])[1]


def test_trozo_angosto_alineado_no_se_descarta_como_vertical(monkeypatch):
    monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", "1")
    from legereocr.salidas.pdf_transcrito import _es_vertical
    vecina = _ln("Resultado del total final", (100, 100, 700, 260))        # 160 de alto
    trozo = _ln("535", (720, 160, 780, 260))                                # 60 de ancho, base 260
    orig = {}
    sal, alineadas = _alinear_trozos_sueltos([vecina, trozo], orig)
    assert alineadas and _es_vertical(sal[1].caja, "535")                   # con la caja nueva se descartaria...
    assert not _es_vertical(orig[id(sal[1])], "535")                        # ...con la original, no


def test_trozos_sueltos_es_opt_in(monkeypatch):
    vecina = _ln("Egg Cheese Biscuit", (295, 987, 668, 1044))
    uno = _ln("1", (259, 993, 275, 1033))
    for valor in (None, "0"):
        if valor is None:
            monkeypatch.delenv("LEGERE_SUELTOS_ALINEAR", raising=False)
        else:
            monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", valor)
        sal, alineadas = _alinear_trozos_sueltos([vecina, uno])
        assert sal[1].caja == uno.caja and not alineadas


def test_las_dos_variables_son_independientes(monkeypatch):
    monkeypatch.setenv("LEGERE_TOPE_MISMA_FILA", "0")
    monkeypatch.setenv("LEGERE_SUELTOS_ALINEAR", "1")
    vecina = _ln("Egg Cheese Biscuit", (295, 987, 668, 1044))
    uno = _ln("1", (259, 993, 275, 1033))
    assert _alinear_trozos_sueltos([vecina, uno])[1]                       # H3 sigue aunque H2' este apagada


def test_tope_misma_fila_es_opt_in(monkeypatch):
    monkeypatch.delenv("LEGERE_TOPE_MISMA_FILA", raising=False)
    renglon = _ln("Bac Egg Ch Bis", (302, 880, 705, 937))
    suelto = _ln(";", (310, 892, 330, 925))
    otra = _ln("1 L Sprite", (301, 935, 503, 990))
    assert _topes_de_fuente([renglon, suelto, otra], 0.5)[id(renglon)] < 10.0     # sin la variable, el trozo sigue acotando


def test_renglon_largo_de_la_misma_fila_sigue_acotando(monkeypatch):
    monkeypatch.setenv("LEGERE_TOPE_MISMA_FILA", "1")
    a = _ln("formula larga uno", (100, 100, 600, 140))
    b = _ln("formula larga dos", (300, 110, 800, 150))                     # misma fila, ambos largos
    topes = _topes_de_fuente([a, b], 1.0)
    assert topes[id(a)] < 20.0
