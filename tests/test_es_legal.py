"""Tests del paquete de dominio es-legal: validadores, corrector contextual, hotwords y registro.

Datos: NITs SINTÉTICOS construidos con el propio algoritmo de pesos; nombres y números de
contrato SIEMPRE ficticios (variante 202600000926, convención del proyecto).
"""

import datetime

import pytest

from legereocr import dominios
from legereocr.api import Legere
from legereocr.dominios import Correccion, es_legal
from legereocr.dominios.es_legal import (
    cdp_rp,
    corregir_campo,
    digito_verificacion,
    extraer_hotwords,
    fecha_es,
    hotwords_es_legal,
    monto_cop,
    monto_en_letras,
    nit_valido,
)

# ------------------------------------------------------------------- NIT ---


@pytest.mark.parametrize("cuerpo, dv", [
    # Sintéticos con DV calculado a mano (verificación del algoritmo de pesos DIAN):
    ("901234567", 7),
    ("911222333", 5),
    ("933444555", 6),
    ("966777888", 2),
    # Sintéticos que cubren los dos tramos de la regla del residuo:
    ("900100005", 0),   # residuo 0 → dv 0
    ("900100009", 1),   # residuo 1 → dv 1
    ("900373115", 3),
    ("800000000", 2),
    ("123456789", 6),
    ("900000000", 5),
    ("12345", 8),       # cuerpo mínimo de 5 dígitos
])
def test_digito_verificacion(cuerpo, dv):
    assert digito_verificacion(cuerpo) == dv


@pytest.mark.parametrize("cuerpo", ["", "abc", "90123456a", "1234567890123456"])
def test_digito_verificacion_entrada_invalida_lanza(cuerpo):
    with pytest.raises(ValueError):
        digito_verificacion(cuerpo)


def test_digito_verificacion_rechaza_digitos_unicode_no_ascii():
    # '²' pasa str.isdigit() pero no es un dígito ASCII: debe rechazarse.
    with pytest.raises(ValueError):
        digito_verificacion("90123456²")


@pytest.mark.parametrize("texto", [
    "901234567-7",
    "901.234.567-7",
    "  901.234.567-7  ",
    "NIT 901.234.567-7",
    "N.I.T.: 901.234.567-7",
    "nit 901234567-7",
    "9012345677",            # DV pegado, sin separador
    "901234567 7",           # DV separado por espacio
    "901.234.567—7",         # guion largo (OCR)
    "901.234.567.7",         # punto como separador del DV
    "911222333-5",
    "900.100.005-0",         # residuo 0
    "933444555-6",
    "12345-8",               # cuerpo mínimo (5 dígitos)
])
def test_nit_valido(texto):
    assert nit_valido(texto) is True


@pytest.mark.parametrize("texto", [
    "901234567-5",           # DV incorrecto
    "901.234.567-3",
    "901234567",             # sin DV explícito (el último dígito como DV no cuadra)
    "1234-5",                # cuerpo de 4 dígitos: corto
    "1234567890123456-1",    # cuerpo de 16: largo
    "901.23.567-4",          # grupos de miles mal formados
    "9O1.234.567-7",         # letras (el validador NO corrige: eso es corregir_campo)
    "NIT",
    "",
    "  ",
    "contrato 800",
])
def test_nit_invalido(texto):
    assert nit_valido(texto) is False


def test_nit_valido_no_lanza_con_tipos_raros():
    assert nit_valido(None) is False
    assert nit_valido(9012345677) is False


# ---------------------------------------------------------------- fechas ---


@pytest.mark.parametrize("texto, esperada", [
    ("30/12/2020", datetime.date(2020, 12, 30)),
    ("30-12-2020", datetime.date(2020, 12, 30)),
    ("3/1/2021", datetime.date(2021, 1, 3)),
    ("03/01/2021", datetime.date(2021, 1, 3)),
    (" 29/02/2020 ", datetime.date(2020, 2, 29)),          # bisiesto
    ("31/12/1999", datetime.date(1999, 12, 31)),
    ("30 de diciembre de 2020", datetime.date(2020, 12, 30)),
    ("30 DE DICIEMBRE DE 2020", datetime.date(2020, 12, 30)),
    ("1º de enero de 2021", datetime.date(2021, 1, 1)),
    ("1° de enero de 2021", datetime.date(2021, 1, 1)),
    ("1ro de enero de 2021", datetime.date(2021, 1, 1)),
    ("3 de marzo del 2024", datetime.date(2024, 3, 3)),
    ("15 de septiembre de 2023", datetime.date(2023, 9, 15)),
    ("15 de setiembre de 2023", datetime.date(2023, 9, 15)),  # variante
    ("30 de diciembre 2020", datetime.date(2020, 12, 30)),    # segundo "de" perdido
])
def test_fecha_es_parsea(texto, esperada):
    assert fecha_es(texto) == esperada


@pytest.mark.parametrize("texto", [
    "29/02/2021",            # no bisiesto
    "31/04/2021",            # abril tiene 30
    "00/12/2020",
    "32/01/2020",
    "30/13/2020",
    "30/12/20",              # año de 2 cifras: ambiguo, fuera
    "30/12/2150",            # fuera del rango plausible
    "30/12/1899",
    "30/12-2020",            # separadores mezclados
    "30 de brumario de 2020",
    "diciembre de 2020",     # sin día
    "30 de diciembre",       # sin año
    "",
    "texto sin fecha",
])
def test_fecha_es_rechaza(texto):
    assert fecha_es(texto) is None


def test_fecha_es_no_lanza_con_tipos_raros():
    assert fecha_es(None) is None
    assert fecha_es(20201230) is None


# ------------------------------------------------------------- monto_cop ---


@pytest.mark.parametrize("texto, valor", [
    ("$45.000.000", 45000000),
    ("45.000.000", 45000000),
    ("$ 45.000.000,50", 45000000.50),
    ("1.234,56", 1234.56),
    ("$1'500.000", 1500000),
    ("$1’500.000", 1500000),         # apóstrofo tipográfico
    ("45000000", 45000000),
    ("$12.345", 12345),              # grupo final de 3 = miles (lectura COP)
    ("$2.500.000,oo", 2500000),      # notación contractual ",oo"
    ("$2.500.000.oo M/CTE", 2500000),
    ("COP 3.000.000", 3000000),
    ("3.000.000 PESOS M/CTE", 3000000),
    ("3.000.000 DE PESOS MONEDA CORRIENTE", 3000000),
    ("($45.000.000)", 45000000),
    ("45,000,000", 45000000),        # estilo anglo tecleado
    ("1,234,567.89", 1234567.89),
    ("45,000", 45000),               # coma + exactamente 3 dígitos = miles
    ("45,50", 45.50),
    ("0,50", 0.50),
    ("1.5", 1.5),                    # punto + 1-2 decimales = decimal
    ("123.45", 123.45),
    ("45.000.000.50", 45000000.50),  # miles con punto y decimal con punto
])
def test_monto_cop_parsea(texto, valor):
    assert monto_cop(texto) == valor


@pytest.mark.parametrize("texto", [
    "",
    "PESOS",
    "M/CTE",
    "12.3456",               # grupo decimal imposible
    "1.23.456",              # grupos de miles rotos
    "1,000,00",
    "$1.000.000,123",        # 3 decimales con miles: COP no
    "-500",
    "$45.000.000 aprox",     # palabra ajena al campo de valor
    "12 y 50",
    "$1.000 $2.000",         # dos cifras: ambiguo
])
def test_monto_cop_rechaza(texto):
    assert monto_cop(texto) is None


def test_monto_cop_tipo_de_retorno():
    assert isinstance(monto_cop("$45.000.000"), int)
    assert isinstance(monto_cop("$45.000.000,50"), float)
    assert monto_cop(None) is None


# ------------------------------------------------------- monto_en_letras ---


@pytest.mark.parametrize("texto, valor", [
    ("CUARENTA Y CINCO MILLONES DE PESOS", 45_000_000),
    ("CUARENTA Y CINCO MILLONES DE PESOS M/CTE", 45_000_000),
    ("cuarenta y cinco millones de pesos", 45_000_000),
    ("UN MILLÓN DOSCIENTOS CINCUENTA MIL PESOS", 1_250_000),
    ("UN MILLON DOSCIENTOS CINCUENTA MIL PESOS", 1_250_000),   # sin tilde (OCR)
    ("VEINTIÚN MILLONES", 21_000_000),
    ("DIECISÉIS MILLONES QUINIENTOS MIL", 16_500_000),
    ("MIL QUINIENTOS MILLONES", 1_500_000_000),
    ("DOS MIL TRESCIENTOS CUARENTA Y CINCO MILLONES SEISCIENTOS MIL",
     2_345_600_000),
    ("NOVECIENTOS NOVENTA Y NUEVE MIL MILLONES", 999_000_000_000),
    ("CIEN MIL", 100_000),
    ("CIENTO UN MIL", 101_000),
    ("UN MIL QUINIENTOS PESOS", 1_500),                        # "un mil" notarial
    ("QUINIENTAS MIL", 500_000),                               # femenino
    ("LA SUMA DE CUARENTA MILLONES DE PESOS", 40_000_000),
    ("CUARENTA MILLONES DE PESOS ($40.000.000) M/CTE", 40_000_000),
    ("QUINIENTOS CINCUENTA PESOS CON CINCUENTA CENTAVOS", 550.50),
    ("SETENTA Y OCHO PESOS CON CINCO CENTAVOS M/CTE", 78.05),
    ("CERO PESOS", 0),
])
def test_monto_en_letras_parsea(texto, valor):
    assert monto_en_letras(texto) == valor


@pytest.mark.parametrize("texto", [
    "",
    "PESOS M/CTE",                       # sin cantidad
    "MILLONES DE PESOS",                 # "millones" sin cantidad
    "UN BILLÓN DE PESOS",                # fuera de alcance (≥ 1e12)
    "CUARENTA Y CINCO MANZANAS",         # palabra ajena
    "CINCO CINCO MILLONES",              # componentes no decrecientes
    "VEINTE CIENTO",
    "MIL MIL",
    "CUARENTA MILLONES CUARENTA MILLONES",
    "$45.000.000",                       # cifras: esto no es letras
    "CON CINCUENTA CENTAVOS",            # solo centavos, sin parte en pesos
])
def test_monto_en_letras_rechaza(texto):
    assert monto_en_letras(texto) is None


def test_monto_en_letras_no_lanza_con_tipos_raros():
    assert monto_en_letras(None) is None
    assert monto_en_letras(45) is None


@pytest.mark.parametrize("letras, cifras", [
    ("CUARENTA Y CINCO MILLONES DE PESOS", "$45.000.000"),
    ("UN MILLÓN DOSCIENTOS MIL PESOS", "$1.200.000"),
    ("TRES MIL QUINIENTOS MILLONES DE PESOS", "$3.500.000.000"),
    ("OCHOCIENTOS NOVENTA Y NUEVE MIL CUATROCIENTOS PESOS", "$899.400"),
    ("DOCE MILLONES TRESCIENTOS CUARENTA Y CINCO MIL SEISCIENTOS SETENTA Y"
     " OCHO PESOS", "$12.345.678"),
    ("MIL PESOS CON VEINTICINCO CENTAVOS", "$1.000,25"),
])
def test_cruce_letras_contra_cifras(letras, cifras):
    # La validación cruzada de la capa relacional: letras ↔ números.
    assert monto_en_letras(letras) == monto_cop(cifras)


# ---------------------------------------------------------------- cdp_rp ---


@pytest.mark.parametrize("texto", [
    "202600000926",
    "CDP No. 2345",
    "cdp 2345",
    "C.D.P. Nº 1234",
    "RP 789456",
    "R.P. No 789456",
    "No. 4567",
    "123-2026",
    "2026-000123",
    "586",                   # consecutivo corto (3 dígitos, el mínimo)
    "1.234",
])
def test_cdp_rp_valido(texto):
    assert cdp_rp(texto) is True


@pytest.mark.parametrize("texto", [
    "30/12/2020",            # una fecha NO es un CDP/RP
    "30-12-2020",
    "12",                    # corto
    "123456789012345678901",  # 21 dígitos: largo
    "ABC-123",
    "CDP",
    "",
])
def test_cdp_rp_invalido(texto):
    assert cdp_rp(texto) is False


def test_cdp_rp_no_lanza_con_tipos_raros():
    assert cdp_rp(None) is False
    assert cdp_rp(2345) is False


# --------------------------------------------------------- corregir_campo ---


def test_corregir_nit_con_confusiones():
    r = corregir_campo("nit", "9O1.234.567-7")
    assert r == Correccion(texto="901.234.567-7", valido=True, corregido=True,
                           valor=None)


def test_corregir_nit_ya_valido_no_toca():
    r = corregir_campo("nit", "901.234.567-7")
    assert (r.texto, r.valido, r.corregido) == ("901.234.567-7", True, False)


def test_corregir_nit_dv_en_letra():
    # La confusión está en el propio dígito de verificación.
    r = corregir_campo("nit", "9OO.1OO.OO5-O")
    assert (r.texto, r.valido, r.corregido) == ("900.100.005-0", True, True)


def test_corregir_nit_dv_incorrecto_devuelve_original_intacto():
    r = corregir_campo("nit", "901.234.567-5")
    assert r == Correccion(texto="901.234.567-5", valido=False, corregido=False,
                           valor=None)


def test_corregir_nit_sustituido_que_no_valida_se_descarta():
    # "9OO.OOO.OOO-1" → "900.000.000-1", pero el DV real de 900000000 es 5:
    # la sustitución NO valida y el original vuelve INTACTO.
    r = corregir_campo("nit", "9OO.OOO.OOO-1")
    assert r == Correccion(texto="9OO.OOO.OOO-1", valido=False, corregido=False,
                           valor=None)


def test_corregir_fecha_numerica():
    r = corregir_campo("fecha", "3O/l2/2O2O")
    assert (r.texto, r.valido, r.corregido) == ("30/12/2020", True, True)
    assert r.valor == datetime.date(2020, 12, 30)


def test_corregir_fecha_larga_no_mutila_el_mes():
    # "DICIEMBRE" contiene I y B: el corrector NUNCA toca tokens que no
    # quedan completamente numéricos.
    r = corregir_campo("fecha", "3O DE DICIEMBRE DE 2O2O")
    assert (r.texto, r.valido, r.corregido) == ("30 DE DICIEMBRE DE 2020", True, True)
    assert r.valor == datetime.date(2020, 12, 30)


def test_corregir_fecha_valida_no_toca():
    r = corregir_campo("fecha", "30 de diciembre de 2020")
    assert (r.valido, r.corregido) == (True, False)
    assert r.valor == datetime.date(2020, 12, 30)


def test_corregir_monto_cifras():
    r = corregir_campo("monto", "$4S.OOO.OOO")
    assert (r.texto, r.valido, r.corregido) == ("$45.000.000", True, True)
    assert r.valor == 45_000_000


def test_corregir_monto_respeta_palabras_de_moneda():
    r = corregir_campo("monto", "$2S0.000 PESOS")
    assert (r.texto, r.valido, r.corregido) == ("$250.000 PESOS", True, True)
    assert r.valor == 250_000


def test_corregir_monto_en_letras_valida_sin_tocar():
    # El campo de valor puede venir en letras: valida (vía monto_en_letras)
    # y las letras jamás se sustituyen.
    r = corregir_campo("monto", "CUARENTA MILLONES DE PESOS")
    assert (r.texto, r.valido, r.corregido) == ("CUARENTA MILLONES DE PESOS",
                                                True, False)
    assert r.valor == 40_000_000


def test_corregir_cdp_y_alias_de_tipo():
    r = corregir_campo("cdp", "2O26OOOOO926")
    assert (r.texto, r.valido, r.corregido) == ("202600000926", True, True)
    r = corregir_campo("RP", "78l456")
    assert (r.texto, r.valido, r.corregido) == ("781456", True, True)
    r = corregir_campo("CDP-RP", "2345")
    assert (r.valido, r.corregido) == (True, False)


def test_corregir_campo_irrecuperable():
    r = corregir_campo("nit", "CONTRATO DE OBRA")
    assert r == Correccion(texto="CONTRATO DE OBRA", valido=False,
                           corregido=False, valor=None)


@pytest.mark.parametrize("tipo", ["texto", "nombre", "parrafo", "", "objeto"])
def test_corregir_campo_tipo_desconocido_lanza(tipo):
    # Texto libre NUNCA: las sustituciones solo son reversibles dentro de un
    # tipo de campo con validador.
    with pytest.raises(ValueError):
        corregir_campo(tipo, "S0LO UN EJEMPLO")


# -------------------------------------------------------------- hotwords ---


def test_hotwords_base():
    base = hotwords_es_legal()
    assert 80 <= len(base) <= 130
    assert len(base) == len(set(base))                 # sin duplicados
    for termino in ("CONTRATO", "PRESTACIÓN", "SERVICIOS", "MUNICIPIO",
                    "SUPERVISOR", "INTERVENTOR", "PÓLIZA"):
        assert termino in base
    assert all(isinstance(t, str) and t for t in base)
    # copia nueva por llamada: mutar el resultado no contamina al siguiente
    base.clear()
    assert len(hotwords_es_legal()) >= 80


def test_extraer_hotwords_entidades_repetidas_y_numeros():
    texto = (
        "CONTRATO DE PRESTACIÓN DE SERVICIOS No. 202600000926\n"
        "entre el MUNICIPIO DE VILLAFICTICIA y PEDRO PABLO PRUEBA PÉREZ\n"
        "VILLAFICTICIA, firmado por PEDRO PABLO PRUEBA PÉREZ como contratista\n"
        "supervisor designado: Carlos Unico\n"
        "VILLAFICTICIA, 30 de diciembre de 2026\n"
    )
    resultado = extraer_hotwords(texto)
    assert "PEDRO PABLO PRUEBA PÉREZ" in resultado     # secuencia repetida (2x)
    assert "202600000926" in resultado                 # número de contrato (1x basta)
    assert "VILLAFICTICIA" in resultado                # suelta repetida (3x)
    assert "Carlos Unico" not in resultado             # aparece una sola vez
    assert "MUNICIPIO" not in resultado                # término base, no entidad
    assert "CONTRATO" not in resultado
    assert "2026" not in resultado                     # los años no son números largos


def test_extraer_hotwords_tope_y_entradas_vacias():
    texto = "ANA MARIA EJEMPLO\nANA MARIA EJEMPLO\n123456 654321 111222333\n"
    assert len(extraer_hotwords(texto, maximo=2)) == 2
    assert extraer_hotwords("") == []
    assert extraer_hotwords("   \n  ") == []
    assert extraer_hotwords(None) == []


def test_extraer_hotwords_texto_comun_no_inventa_entidades():
    texto = ("el contratista se obliga para con el municipio a ejecutar\n"
             "las obligaciones del contrato segun la propuesta presentada\n")
    assert extraer_hotwords(texto) == []


# ----------------------------------------------- registro y API (Legere) ---


def test_obtener_devuelve_modulo_con_contrato_completo():
    mod = dominios.obtener("es-legal")
    assert mod is es_legal
    assert mod.NOMBRE == "es-legal"
    # Contrato documentado en dominios/__init__.py:
    assert callable(mod.hotwords)
    assert callable(mod.extraer_hotwords)
    assert callable(mod.corregir_campo)
    assert isinstance(mod.VALIDADORES, dict)
    for tipo in ("nit", "fecha", "monto", "monto_letras", "cdp", "rp"):
        assert callable(mod.VALIDADORES[tipo])
    assert mod.hotwords() == hotwords_es_legal()
    assert callable(mod.rutas_lm)        # export opcional: es-legal SÍ trae LM


def test_rutas_lm_solo_rutas_y_sin_artefactos_none(tmp_path):
    """``rutas_lm``: (None, None) sin artefactos; rutas si existen; unigramas opcional."""
    from legereocr.dominios.es_legal import rutas_lm

    assert rutas_lm(tmp_path) == (None, None)
    assert rutas_lm(tmp_path / "no_existe") == (None, None)

    (tmp_path / "lm").mkdir()
    bin_lm = tmp_path / "lm" / "es_legal_4gram.bin"
    bin_lm.write_bytes(b"")
    assert rutas_lm(tmp_path) == (str(bin_lm), None)     # sin whitelist: degradado

    unigramas = tmp_path / "lm" / "es_legal_unigramas.txt"
    unigramas.write_text("de\n", encoding="utf-8")
    assert rutas_lm(tmp_path) == (str(bin_lm), str(unigramas))
    assert rutas_lm(str(tmp_path)) == (str(bin_lm), str(unigramas))  # str también


@pytest.mark.parametrize("nombre", ["es-legal", "es_legal", "ES-LEGAL", " es-legal "])
def test_obtener_normaliza_el_nombre(nombre):
    assert dominios.obtener(nombre) is es_legal
    assert dominios.normalizar(nombre) == "es-legal"


def test_obtener_desconocido_lanza_con_disponibles():
    with pytest.raises(ValueError, match="es-legal"):
        dominios.obtener("facturas")
    with pytest.raises(ValueError):
        dominios.normalizar("")


def test_validadores_del_registro_funcionan():
    v = dominios.obtener("es-legal").VALIDADORES
    assert v["nit"]("901.234.567-7") is True
    assert v["fecha"]("30/12/2020") == datetime.date(2020, 12, 30)
    assert v["monto"]("$1.000") == 1000
    assert v["monto_letras"]("MIL PESOS") == 1000
    assert v["cdp"]("202600000926") is True


def test_legere_almacena_y_expone_dominio(tmp_path):
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1,
                 dominio="es-legal")
    assert ocr.dominio == "es-legal"
    # El opt-in adopta los hotwords base del paquete (ranura genérica); sin
    # artefactos del LM instalados no aporta LM y el beam default queda "off".
    assert ocr._combinar_hotwords(None) == hotwords_es_legal()
    assert ocr.perfil.lm_ruta is None and ocr.perfil.beam == "off"
    # Los del usuario van primero y se combinan sin duplicados:
    con_propios = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe",
                         workers=1, dominio="es-legal",
                         hotwords=["ACME S.A.S.", "CONTRATO"])
    combinadas = con_propios._combinar_hotwords(None)
    assert combinadas[0] == "ACME S.A.S."
    assert combinadas.count("CONTRATO") == 1
    # Canónico aunque venga con guion bajo:
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1,
                 dominio="es_legal")
    assert ocr.dominio == "es-legal"
    # El dominio declarado se resuelve a módulo desde fuera.
    assert dominios.obtener(ocr.dominio) is es_legal


def test_legere_sin_dominio_por_defecto(tmp_path):
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1)
    assert ocr.dominio is None
    # Núcleo puro: sin dominio no entra ni un hotword del léxico es-legal.
    assert ocr._combinar_hotwords(None) == []


def test_legere_dominio_desconocido_lanza(tmp_path):
    with pytest.raises(ValueError, match="dominio desconocido"):
        Legere(perfil="minimo", modelos_dir=tmp_path / "no_existe", workers=1,
               dominio="inexistente")
