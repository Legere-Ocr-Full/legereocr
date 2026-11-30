"""Prueba de TAREA (extracción ciega de campos): corpus + carriles + paquete ciego.

Mide lo que de verdad importa al consumidor final: ¿desde qué salida de OCR un
extractor (LLM o humano) saca MÁS campos correctos? Cuatro carriles por
documento, anonimizados:

  A = paddle-espejo, texto crudo (el runner de fase0 en .venv-paddle)
  B = legere ``texto()``            (texto plano confiable)
  C = legere ``layout_texto()``     (cuadrícula espacial)
  D = legere ``markdown()``         (relaciones + tablas como registros)

Corpus: 20 documentos-imagen con campos de verdad conocida —

  * doc_01..doc_12 SINTÉTICOS (este script, semilla 42): formularios y tablas
    variados con 8-12 campos c/u (expediente, fechas, montos, nombres
    ficticios, NITs sintéticos, celdas de tabla). Nada de datos reales.
  * doc_13..doc_20 DERIVADOS del corpus GT de fase0 (variante ``limpia`` de 8
    items nativos): los campos se curaron A MANO desde el texto GT y se
    verificaron contra el render (``derivados_campos.json``, PRIVADO).

Etapas (reanudables; sin argumentos corre las tres en orden):

  --corpus    genera/copia las imágenes y escribe ``campos_gt.json``
  --carriles  corre legere (B, C, D — un solo ``analizar(tablas=True)`` por
              doc) y vuelca A desde ``paddle_espejo.jsonl`` (correr antes
              ``.venv-paddle\\Scripts\\python.exe benchmark\\tarea\\correr_paddle_tarea.py``)
  --ciego     baraja A-D → L1-L4 por documento (semilla 42) y empaqueta
              ``ciego/doc_NN/L1.txt..L4.txt + solicitud.json``; el mapeo
              carril↔etiqueta queda APARTE en ``mapeo.json`` (el extractor
              que trabaje sobre ``ciego/`` NO debe verlo).

Después: las extracciones se puntúan con ``puntuar.py``.

PRIVACIDAD: todo ``benchmark/tarea/`` menos los scripts está gitignorado — los
docs 13-20 derivan de documentos reales de la carpeta local de datos.

Uso:
    .venv\\Scripts\\python.exe benchmark\\tarea\\generar.py [--corpus|--carriles|--ciego] [--rehacer]
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

TAREA = RAIZ / "benchmark" / "tarea"
CORPUS = TAREA / "corpus"
CARRILES = TAREA / "carriles"
CIEGO = TAREA / "ciego"
FASE0 = RAIZ / "benchmark" / "fase0" / "corpus"

SEMILLA = 42
ANCHO, ALTO = 1700, 2200          # carta a ~200 dpi
MARGEN = 130
CARRIL_NOMBRES = {
    "A": "paddle-espejo texto crudo (fase0, .venv-paddle)",
    "B": "legere texto()",
    "C": "legere layout_texto()",
    "D": "legere markdown() con relaciones y tablas",
}

# ------------------------- léxico 100 % sintético -------------------------

NOMBRES = ["MARÍA FERNANDA", "CARLOS ANDRÉS", "LAURA VALENTINA", "JUAN PABLO",
           "DIANA CAROLINA", "PEDRO ANTONIO", "SOFÍA ALEJANDRA", "MIGUEL ÁNGEL",
           "PAULA ANDREA", "JORGE ENRIQUE", "CAMILA ROCÍO", "ANDRÉS FELIPE"]
APELLIDOS = ["LÓPEZ RUEDA", "TORRES MEJÍA", "RAMÍREZ OSPINO", "CASTRO VARGAS",
             "MORALES DUARTE", "PARRA SALCEDO", "GUTIÉRREZ PINO", "ROJAS CANTOR",
             "SUÁREZ BELLO", "ACOSTA NIETO", "MOLINA PARDO", "CÁRDENAS REYES"]
ENTIDADES = ["INSTITUTO TÉCNICO DE PRUEBAS DEL SUR",
             "FONDO MUNICIPAL DE EJEMPLO",
             "CORPORACIÓN DEMOSTRATIVA DEL CENTRO",
             "AGENCIA PILOTO DE SERVICIOS GENERALES",
             "UNIDAD ADMINISTRATIVA DE ENSAYO"]
CIUDADES = ["Florencia", "Neiva", "Ibagué", "Popayán", "Villavicencio", "Pasto"]
OBJETOS = ["la prestación de servicios profesionales de apoyo a la gestión",
           "el suministro de elementos de papelería y oficina",
           "el mantenimiento preventivo de los equipos de cómputo",
           "la interventoría técnica de las obras menores",
           "la capacitación del personal administrativo"]
ITEMS = ["Resma de papel tamaño carta", "Tóner para impresora láser",
         "Servicio de mantenimiento preventivo", "Licencia de software ofimático",
         "Escritorio metálico de dos cajones", "Silla ergonómica con brazos",
         "Computador portátil de 14 pulgadas", "Kit de papelería general",
         "Archivador vertical de cuatro gavetas", "Videoproyector portátil",
         "Disco duro externo de 2 TB", "Tablero acrílico borrable"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
PARRAFO_BASE = ("Las partes acuerdan que la ejecución se adelantará conforme a "
                "las especificaciones del anexo técnico y a las condiciones "
                "pactadas en el presente documento, garantizando la correcta "
                "aplicación de los recursos y la entrega oportuna de los "
                "bienes y servicios contratados.")


def _nombre(rng: random.Random) -> str:
    return f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)}"


def _fecha(rng: random.Random) -> str:
    dia, mes = rng.randint(1, 28), rng.randint(1, 12)
    anio = rng.choice([2025, 2026])
    formato = rng.choice(["num", "texto", "iso"])
    if formato == "num":
        return f"{dia:02d}/{mes:02d}/{anio}"
    if formato == "iso":
        return f"{anio}-{mes:02d}-{dia:02d}"
    return f"{dia} de {MESES[mes - 1]} de {anio}"


def _monto(rng: random.Random, maximo: int = 250_000_000) -> tuple[str, int]:
    valor = rng.randrange(400_000, maximo, 10_000)
    texto = f"{valor:,}".replace(",", ".")
    return rng.choice([f"${texto}", f"{texto} COP", f"$ {texto}"]), valor


def _formato_monto(valor: int, estilo: str = "$") -> str:
    texto = f"{valor:,}".replace(",", ".")
    return f"${texto}" if estilo == "$" else f"{texto} COP"


def _expediente(rng: random.Random) -> str:
    return f"EXP-{rng.choice([2025, 2026])}-{rng.randint(10000, 99999)}"


def _contrato(rng: random.Random) -> str:
    # familia del número canónico de fixtures (202600000926): jamás uno real
    return f"20260000{rng.randint(1000, 9999)}"


def _nit(rng: random.Random) -> str:
    return (f"9{rng.randint(10, 99)}.{rng.randint(100, 999)}."
            f"{rng.randint(100, 999)}-{rng.randint(0, 9)}")


# ------------------------------- dibujo PIL -------------------------------

def _cargar_fuente(nombre: str, tam: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(rf"C:\Windows\Fonts\{nombre}", tam)
    except OSError:
        return ImageFont.load_default(size=tam)


def _fuentes():
    return {"titulo": _cargar_fuente("arialbd.ttf", 52),
            "sub": _cargar_fuente("arialbd.ttf", 38),
            "negrita": _cargar_fuente("arialbd.ttf", 34),
            "normal": _cargar_fuente("arial.ttf", 34),
            "chica": _cargar_fuente("arial.ttf", 30)}


def _fuente_que_quepa(dibujo, texto: str, ancho_max: float, base_tam: int = 34):
    """Fuente arial del mayor tamaño (<= base) con el que ``texto`` CABE.

    Un valor de verdad conocida JAMÁS se trunca ni se deja desbordar sobre la
    caja vecina (doc_06 de la primera corrida: la entidad pisaba a la ciudad y
    ningún carril podía leer ninguna de las dos — GT injusto). Si ni el tamaño
    mínimo cabe, se devuelve igual: preferible glifo chico a valor amputado.
    """
    for tam in range(base_tam, 17, -3):
        fuente = _cargar_fuente("arial.ttf", tam)
        if dibujo.textlength(texto, font=fuente) <= ancho_max:
            return fuente
    return _cargar_fuente("arial.ttf", 18)


def _envolver(texto: str, fuente, dibujo, ancho_max: float) -> list[str]:
    lineas, actual = [], ""
    for palabra in texto.split():
        prueba = f"{actual} {palabra}".strip()
        if dibujo.textlength(prueba, font=fuente) <= ancho_max or not actual:
            actual = prueba
        else:
            lineas.append(actual)
            actual = palabra
    if actual:
        lineas.append(actual)
    return lineas


def _tabla(dibujo, fuentes, x0: int, y0: int, anchos: list[int],
           filas: list[list[str]], alto_fila: int = 66) -> int:
    """Tabla con bordes (la convención que SLANet resuelve mejor); devuelve y final."""
    cols = [x0]
    for a in anchos:
        cols.append(cols[-1] + a)
    ys = [y0 + i * alto_fila for i in range(len(filas) + 1)]
    for x in cols:
        dibujo.line([(x, ys[0]), (x, ys[-1])], fill="black", width=3)
    for y in ys:
        dibujo.line([(cols[0], y), (cols[-1], y)], fill="black", width=3)
    for i, fila in enumerate(filas):
        fuente = fuentes["negrita"] if i == 0 else fuentes["normal"]
        for j, celda in enumerate(fila):
            texto = str(celda)
            if dibujo.textlength(texto, font=fuente) > anchos[j] - 24:
                # jamás truncar un valor (puede ser GT): achicar hasta que quepa
                fuente_celda = _fuente_que_quepa(dibujo, texto, anchos[j] - 24)
            else:
                fuente_celda = fuente
            dibujo.text((cols[j] + 12, ys[i] + 14), texto, fill="black",
                        font=fuente_celda)
    return ys[-1]


def _campo_renglon(dibujo, fuentes, x: int, y: int, etiqueta: str, valor: str) -> None:
    dibujo.text((x, y), f"{etiqueta}:", fill="black", font=fuentes["negrita"])
    despl = dibujo.textlength(f"{etiqueta}:", font=fuentes["negrita"])
    dibujo.text((x + despl + 18, y), str(valor), fill="black", font=fuentes["normal"])


# --------------------------- plantillas sintéticas ---------------------------

def _items_tabla(rng: random.Random, n: int) -> tuple[list[list[str]], list[dict], int]:
    """Tabla de ítems coherente (total = suma) + campos GT de celdas elegidas."""
    descripciones = rng.sample(ITEMS, n)
    filas = [["ITEM", "DESCRIPCION", "CANTIDAD", "VALOR TOTAL"]]
    total = 0
    valores = []
    for i, desc in enumerate(descripciones, start=1):
        cantidad = rng.randint(1, 40)
        _, valor = _monto(rng, 40_000_000)
        total += valor
        valores.append((str(i), desc, str(cantidad), _formato_monto(valor)))
        filas.append([str(i), desc, str(cantidad), _formato_monto(valor)])
    elegidas = rng.sample(range(1, n + 1), min(3, n))
    campos = []
    for fila_n in elegidas:
        col = rng.choice(["CANTIDAD", "VALOR TOTAL", "DESCRIPCION"])
        indice = {"CANTIDAD": 2, "VALOR TOTAL": 3, "DESCRIPCION": 1}[col]
        nombre = {"CANTIDAD": f"cantidad_item_{fila_n}",
                  "VALOR TOTAL": f"valor_total_item_{fila_n}",
                  "DESCRIPCION": f"descripcion_item_{fila_n}"}[col]
        tipo = {"CANTIDAD": "codigo", "VALOR TOTAL": "monto",
                "DESCRIPCION": "texto"}[col]
        campos.append({"nombre": nombre, "tipo": tipo,
                       "valor": valores[fila_n - 1][indice]})
    return filas, campos, total


def _doc_acta(rng: random.Random, dibujo, fuentes) -> list[dict]:
    """Acta de inicio: título + campos en renglones + tabla de ítems + total."""
    campos = [
        {"nombre": "numero_expediente", "tipo": "codigo", "valor": _expediente(rng)},
        {"nombre": "numero_contrato", "tipo": "codigo", "valor": _contrato(rng)},
        {"nombre": "fecha_acta", "tipo": "fecha", "valor": _fecha(rng)},
        {"nombre": "nombre_contratista", "tipo": "texto", "valor": _nombre(rng)},
        {"nombre": "nombre_supervisor", "tipo": "texto", "valor": _nombre(rng)},
        {"nombre": "ciudad", "tipo": "texto", "valor": rng.choice(CIUDADES)},
    ]
    titulo = "ACTA DE INICIO DE CONTRATO"
    dibujo.text(((ANCHO - dibujo.textlength(titulo, font=fuentes["titulo"])) / 2, 150),
                titulo, fill="black", font=fuentes["titulo"])
    y = 300
    etiquetas = {"numero_expediente": "Número de expediente",
                 "numero_contrato": "Número de contrato",
                 "fecha_acta": "Fecha del acta",
                 "nombre_contratista": "Contratista",
                 "nombre_supervisor": "Supervisor",
                 "ciudad": "Ciudad"}
    for campo in campos:
        _campo_renglon(dibujo, fuentes, MARGEN, y, etiquetas[campo["nombre"]],
                       campo["valor"])
        y += 64
    y += 40
    dibujo.text((MARGEN, y), "RELACIÓN DE ÍTEMS CONTRATADOS",
                fill="black", font=fuentes["sub"])
    y += 70
    filas, campos_tabla, total = _items_tabla(rng, rng.randint(3, 5))
    y = _tabla(dibujo, fuentes, MARGEN, y, [130, 760, 230, 320], filas) + 50
    campos += campos_tabla
    monto_total = _formato_monto(total)
    _campo_renglon(dibujo, fuentes, MARGEN, y, "Valor total del contrato",
                   monto_total)
    campos.append({"nombre": "monto_total", "tipo": "monto", "valor": monto_total})
    y += 90
    for linea in _envolver(PARRAFO_BASE, fuentes["normal"], dibujo,
                           ANCHO - 2 * MARGEN):
        dibujo.text((MARGEN, y), linea, fill="black", font=fuentes["normal"])
        y += 48
    return campos


def _doc_formulario(rng: random.Random, dibujo, fuentes) -> list[dict]:
    """Formulario puro: rejilla de cajas con la etiqueta arriba y el valor dentro."""
    fecha_nac = _fecha(rng)
    monto_txt, _ = _monto(rng)
    pares = [
        ("Número de radicado", "numero_radicado", "codigo",
         f"RAD-{rng.randint(2025, 2026)}-{rng.randint(100000, 999999)}"),
        ("Número de expediente", "numero_expediente", "codigo", _expediente(rng)),
        ("Fecha de radicación", "fecha_radicacion", "fecha", _fecha(rng)),
        ("Nombre completo", "nombre_solicitante", "texto", _nombre(rng).title()),
        ("Documento de identidad", "documento_solicitante", "codigo",
         str(rng.randint(10_000_000, 1_199_999_999))),
        ("NIT de la entidad", "nit_entidad", "codigo", _nit(rng)),
        ("Entidad", "nombre_entidad", "texto", rng.choice(ENTIDADES)),
        ("Ciudad", "ciudad", "texto", rng.choice(CIUDADES)),
        ("Fecha de nacimiento", "fecha_nacimiento", "fecha", fecha_nac),
        ("Valor solicitado", "valor_solicitado", "monto", monto_txt),
        ("Plazo en meses", "plazo_meses", "codigo", str(rng.randint(2, 12))),
        ("Teléfono de contacto", "telefono_contacto", "codigo",
         f"3{rng.randint(100000000, 199999999)}"),
    ]
    titulo = "FORMULARIO ÚNICO DE REGISTRO"
    dibujo.text(((ANCHO - dibujo.textlength(titulo, font=fuentes["titulo"])) / 2, 140),
                titulo, fill="black", font=fuentes["titulo"])
    y = 300
    ancho_caja = (ANCHO - 2 * MARGEN - 60) // 2
    campos = []
    for i, (etiqueta, nombre, tipo, valor) in enumerate(pares):
        x = MARGEN + (i % 2) * (ancho_caja + 60)
        fila_y = y + (i // 2) * 170
        dibujo.text((x, fila_y), etiqueta, fill="black", font=fuentes["negrita"])
        dibujo.rectangle([x, fila_y + 46, x + ancho_caja, fila_y + 116],
                         outline="black", width=3)
        # el valor SIEMPRE cabe dentro de su caja (GT justo: doc_06 v1 pisaba
        # la caja vecina y ningún carril podía leerlo)
        dibujo.text((x + 16, fila_y + 60), str(valor), fill="black",
                    font=_fuente_que_quepa(dibujo, str(valor), ancho_caja - 32))
        campos.append({"nombre": nombre, "tipo": tipo, "valor": str(valor)})
    pie = y + 6 * 170 + 60
    for linea in _envolver("Declaro que la información consignada en este "
                           "formulario es veraz y autorizo su verificación "
                           "por los canales dispuestos para tal fin.",
                           fuentes["chica"], dibujo, ANCHO - 2 * MARGEN):
        dibujo.text((MARGEN, pie), linea, fill="black", font=fuentes["chica"])
        pie += 42
    return campos


def _doc_certificado(rng: random.Random, dibujo, fuentes) -> list[dict]:
    """Certificado: párrafos con datos incrustados + tabla chica de aportes."""
    entidad = rng.choice(ENTIDADES)
    nit = _nit(rng)
    persona = _nombre(rng)
    cedula = str(rng.randint(10_000_000, 1_199_999_999))
    contrato = _contrato(rng)
    desde, hasta = _fecha(rng), _fecha(rng)
    ciudad = rng.choice(CIUDADES)
    fecha_cert = _fecha(rng)
    firmante = _nombre(rng).title()
    campos = [
        {"nombre": "nombre_entidad", "tipo": "texto", "valor": entidad},
        {"nombre": "nit_entidad", "tipo": "codigo", "valor": nit},
        {"nombre": "nombre_certificado", "tipo": "texto", "valor": persona},
        {"nombre": "cedula_certificado", "tipo": "codigo", "valor": cedula},
        {"nombre": "numero_contrato", "tipo": "codigo", "valor": contrato},
        {"nombre": "fecha_desde", "tipo": "fecha", "valor": desde},
        {"nombre": "fecha_hasta", "tipo": "fecha", "valor": hasta},
        {"nombre": "ciudad_expedicion", "tipo": "texto", "valor": ciudad},
        {"nombre": "fecha_certificado", "tipo": "fecha", "valor": fecha_cert},
        {"nombre": "nombre_firmante", "tipo": "texto", "valor": firmante},
    ]
    y = 170
    for linea, fuente in ((entidad, fuentes["sub"]), (f"NIT {nit}", fuentes["normal"])):
        dibujo.text(((ANCHO - dibujo.textlength(linea, font=fuente)) / 2, y),
                    linea, fill="black", font=fuente)
        y += 56
    y += 70
    dibujo.text(((ANCHO - dibujo.textlength("CERTIFICA", font=fuentes["titulo"])) / 2, y),
                "CERTIFICA", fill="black", font=fuentes["titulo"])
    y += 130
    cuerpo = (f"Que {persona}, identificado(a) con cédula de ciudadanía No. "
              f"{cedula}, ejecutó el contrato No. {contrato} suscrito con esta "
              f"entidad, con fecha de inicio {desde} y fecha de terminación "
              f"{hasta}, cumpliendo a satisfacción el objeto pactado, "
              f"consistente en {rng.choice(OBJETOS)}.")
    for linea in _envolver(cuerpo, fuentes["normal"], dibujo, ANCHO - 2 * MARGEN):
        dibujo.text((MARGEN, y), linea, fill="black", font=fuentes["normal"])
        y += 50
    y += 50
    dibujo.text((MARGEN, y), "APORTES VERIFICADOS", fill="black", font=fuentes["sub"])
    y += 66
    filas, campos_tabla, _ = _items_tabla(rng, 2)
    y = _tabla(dibujo, fuentes, MARGEN, y, [130, 760, 230, 320], filas) + 70
    campos += campos_tabla
    cierre = f"Se expide en {ciudad}, el {fecha_cert}."
    dibujo.text((MARGEN, y), cierre, fill="black", font=fuentes["normal"])
    y += 130
    dibujo.line([(MARGEN, y + 52), (MARGEN + 560, y + 52)], fill="black", width=3)
    dibujo.text((MARGEN, y + 64), firmante, fill="black", font=fuentes["normal"])
    dibujo.text((MARGEN, y + 110), "Coordinación de Talento Humano",
                fill="black", font=fuentes["chica"])
    return campos


def _doc_orden(rng: random.Random, dibujo, fuentes) -> list[dict]:
    """Orden de compra: cabecera de campos a dos columnas + tabla grande."""
    orden = f"OC-{rng.choice([2025, 2026])}-{rng.randint(1000, 9999)}"
    cdp = f"{rng.choice([2025, 2026])}01{rng.randint(1000, 9999)}"
    campos = [
        {"nombre": "numero_orden", "tipo": "codigo", "valor": orden},
        {"nombre": "fecha_orden", "tipo": "fecha", "valor": _fecha(rng)},
        {"nombre": "numero_cdp", "tipo": "codigo", "valor": cdp},
        {"nombre": "fecha_cdp", "tipo": "fecha", "valor": _fecha(rng)},
        {"nombre": "nombre_proveedor", "tipo": "texto", "valor": _nombre(rng).title()},
        {"nombre": "nit_proveedor", "tipo": "codigo", "valor": _nit(rng)},
        {"nombre": "ciudad_entrega", "tipo": "texto", "valor": rng.choice(CIUDADES)},
    ]
    titulo = "ORDEN DE COMPRA"
    dibujo.text(((ANCHO - dibujo.textlength(titulo, font=fuentes["titulo"])) / 2, 140),
                titulo, fill="black", font=fuentes["titulo"])
    dibujo.text(((ANCHO - dibujo.textlength(orden, font=fuentes["sub"])) / 2, 220),
                orden, fill="black", font=fuentes["sub"])
    etiquetas = {"numero_orden": "Número de orden", "fecha_orden": "Fecha de la orden",
                 "numero_cdp": "CDP No.", "fecha_cdp": "Fecha del CDP",
                 "nombre_proveedor": "Proveedor", "nit_proveedor": "NIT",
                 "ciudad_entrega": "Ciudad de entrega"}
    y = 330
    for i, campo in enumerate(campos):
        x = MARGEN + (i % 2) * ((ANCHO - 2 * MARGEN) // 2 + 20)
        _campo_renglon(dibujo, fuentes, x, y + (i // 2) * 64,
                       etiquetas[campo["nombre"]], campo["valor"])
    y += ((len(campos) + 1) // 2) * 64 + 60
    filas, campos_tabla, total = _items_tabla(rng, rng.randint(4, 6))
    y = _tabla(dibujo, fuentes, MARGEN, y, [130, 760, 230, 320], filas) + 50
    campos += campos_tabla
    monto_total = _formato_monto(total, rng.choice(["$", "COP"]))
    _campo_renglon(dibujo, fuentes, MARGEN, y, "Valor total de la orden", monto_total)
    campos.append({"nombre": "monto_total", "tipo": "monto", "valor": monto_total})
    y += 90
    for linea in _envolver("La entrega se realizará en la sede principal dentro "
                           "de los plazos pactados; la factura debe citar el "
                           "número de la presente orden de compra.",
                           fuentes["chica"], dibujo, ANCHO - 2 * MARGEN):
        dibujo.text((MARGEN, y), linea, fill="black", font=fuentes["chica"])
        y += 42
    return campos


PLANTILLAS = [("acta", _doc_acta), ("formulario", _doc_formulario),
              ("certificado", _doc_certificado), ("orden", _doc_orden)]


def generar_sinteticos() -> list[dict]:
    """12 documentos sintéticos (3 por plantilla, semilla 42 por doc)."""
    from PIL import Image, ImageDraw

    CORPUS.mkdir(parents=True, exist_ok=True)
    documentos = []
    for i in range(12):
        doc_id = f"doc_{i + 1:02d}"
        nombre_plantilla, plantilla = PLANTILLAS[i % len(PLANTILLAS)]
        rng = random.Random(f"{SEMILLA}:{doc_id}")
        img = Image.new("RGB", (ANCHO, ALTO), "white")
        campos = plantilla(rng, ImageDraw.Draw(img), _fuentes())
        ruta = CORPUS / f"{doc_id}.png"
        img.save(ruta)
        assert 8 <= len(campos) <= 13, (doc_id, len(campos))
        documentos.append({"id": doc_id, "origen": f"sintetico:{nombre_plantilla}",
                           "imagen": f"corpus/{doc_id}.png", "campos": campos})
        print(f"  {doc_id}: {nombre_plantilla}, {len(campos)} campos")
    return documentos


def copiar_derivados() -> list[dict]:
    """doc_13..20: variante limpia de los 8 items nativos curados a mano."""
    derivados = json.loads((TAREA / "derivados_campos.json").read_text(encoding="utf-8"))
    manifest = json.loads((FASE0 / "manifest.json").read_text(encoding="utf-8"))
    por_id = {item["id"]: item for item in manifest["items"]}
    documentos = []
    for doc_id, info in sorted(derivados["documentos"].items()):
        origen = FASE0 / por_id[info["fase0_id"]]["variantes"]["limpia"]["archivo"]
        destino = CORPUS / f"{doc_id}.png"
        if not destino.exists():
            shutil.copyfile(origen, destino)
        documentos.append({"id": doc_id, "origen": f"fase0:{info['fase0_id']}",
                           "imagen": f"corpus/{doc_id}.png",
                           "campos": info["campos"]})
        print(f"  {doc_id}: {info['fase0_id']} (limpia), {len(info['campos'])} campos")
    return documentos


def etapa_corpus(rehacer: bool) -> None:
    gt_path = TAREA / "campos_gt.json"
    if gt_path.exists() and not rehacer:
        print("corpus: campos_gt.json ya existe (usar --rehacer para regenerar)")
        return
    print("corpus: generando sintéticos doc_01..doc_12")
    documentos = generar_sinteticos()
    print("corpus: copiando derivados doc_13..doc_20 (fase0 limpia)")
    documentos += copiar_derivados()
    gt = {"_nota": "Verdad conocida de la prueba de tarea. PRIVADO (gitignorado): "
                   "doc_13..20 derivan de documentos reales de la carpeta local de datos.",
          "semilla": SEMILLA,
          "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "carriles": CARRIL_NOMBRES,
          "documentos": documentos}
    gt_path.write_text(json.dumps(gt, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8", newline="\n")
    total = sum(len(d["campos"]) for d in documentos)
    print(f"corpus: 20 documentos, {total} campos → {gt_path}")


# ------------------------------ carriles B/C/D ------------------------------

def etapa_carriles(rehacer: bool, limite: int | None = None) -> None:
    """B/C/D con legere (UN ``analizar(tablas=...)`` por doc) y A desde paddle."""
    from legereocr.api import Legere, _texto_pagina
    from legereocr.motores.descarga import ruta_modelo
    from legereocr.salidas.layout_texto import layout_texto
    from legereocr.salidas.markdown import markdown

    gt = json.loads((TAREA / "campos_gt.json").read_text(encoding="utf-8"))
    CARRILES.mkdir(exist_ok=True)
    con_tablas = all(ruta_modelo(c, RAIZ / "modelos").is_file()
                     for c in ("layout_s", "tabla_slanet"))
    if not con_tablas:
        print("AVISO: modelos de tablas ausentes — el carril D irá sin nivel 3")
    ocr = Legere(modelos_dir=RAIZ / "modelos")   # defaults reales (perfil auto)
    meta_path = CARRILES / "meta_legere.json"
    meta = (json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists() and not rehacer else
            {"perfil": ocr.perfil.nombre, "tablas_nivel3": con_tablas, "docs": {}})
    pendientes = [d for d in gt["documentos"]
                  if rehacer or not (CARRILES / d["id"] / "D.txt").exists()]
    if limite:
        pendientes = pendientes[:limite]
    print(f"carriles legere: {len(pendientes)} documentos pendientes")
    for d in pendientes:
        carpeta = CARRILES / d["id"]
        carpeta.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        doc = ocr.analizar(RAIZ / "benchmark" / "tarea" / d["imagen"],
                           tablas=con_tablas)
        t_analisis = time.perf_counter() - t0
        carril_b = "\n\n".join(_texto_pagina(p) for p in doc.paginas)
        salidas = {"B": carril_b, "C": layout_texto(doc), "D": markdown(doc)}
        for carril, contenido in salidas.items():
            (carpeta / f"{carril}.txt").write_text(contenido, encoding="utf-8",
                                                   newline="\n")
        n_tablas = sum(len(getattr(p, "tablas", []) or []) for p in doc.paginas)
        meta["docs"][d["id"]] = {
            "tiempo_analizar_s": round(t_analisis, 2),
            "n_lineas": sum(len(p.lineas) for p in doc.paginas),
            "n_tablas_nivel3": n_tablas,
            "tablas_error": doc.paginas[0].diagnostico.get("tablas_error"),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8", newline="\n")
        print(f"  {d['id']}: {t_analisis:.1f}s, {n_tablas} tabla(s) nivel 3")
    _volcar_carril_a(gt)


def _volcar_carril_a(gt: dict) -> None:
    """A.txt desde ``paddle_espejo.jsonl`` (lo produce correr_paddle_tarea.py)."""
    jsonl = TAREA / "paddle_espejo.jsonl"
    if not jsonl.exists():
        print("carril A: paddle_espejo.jsonl NO existe — correr antes:\n"
              "  .venv-paddle\\Scripts\\python.exe benchmark\\tarea\\correr_paddle_tarea.py")
        return
    registros = {}
    for linea in jsonl.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            d = json.loads(linea)
            registros[d["id"]] = d
    faltan = [d["id"] for d in gt["documentos"] if d["id"] not in registros]
    if faltan:
        print(f"carril A: faltan {len(faltan)} docs en el jsonl: {faltan}")
    volcados = 0
    for d in gt["documentos"]:
        reg = registros.get(d["id"])
        if reg is None or "texto" not in reg:
            continue
        carpeta = CARRILES / d["id"]
        carpeta.mkdir(exist_ok=True)
        (carpeta / "A.txt").write_text(reg["texto"], encoding="utf-8", newline="\n")
        volcados += 1
    print(f"carril A: {volcados}/20 volcados desde {jsonl.name}")


# ------------------------------ paquete ciego ------------------------------

def etapa_ciego(rehacer: bool) -> None:
    """Baraja A-D → L1-L4 por doc (semilla 42) y arma ``ciego/`` + ``mapeo.json``."""
    gt = json.loads((TAREA / "campos_gt.json").read_text(encoding="utf-8"))
    mapeo_path = TAREA / "mapeo.json"
    if mapeo_path.exists() and not rehacer:
        mapeo = json.loads(mapeo_path.read_text(encoding="utf-8"))["mapeo"]
    else:
        mapeo = {}
    CIEGO.mkdir(exist_ok=True)
    completos = 0
    for d in gt["documentos"]:
        carpeta_origen = CARRILES / d["id"]
        rutas = {c: carpeta_origen / f"{c}.txt" for c in "ABCD"}
        if not all(r.exists() for r in rutas.values()):
            print(f"  {d['id']}: carriles incompletos "
                  f"({[c for c, r in rutas.items() if not r.exists()]}) — se salta")
            continue
        if d["id"] not in mapeo:
            carriles = list("ABCD")
            random.Random(f"{SEMILLA}:{d['id']}").shuffle(carriles)
            mapeo[d["id"]] = {f"L{i + 1}": carril
                              for i, carril in enumerate(carriles)}
        destino = CIEGO / d["id"]
        destino.mkdir(exist_ok=True)
        for etiqueta, carril in mapeo[d["id"]].items():
            shutil.copyfile(rutas[carril], destino / f"{etiqueta}.txt")
        solicitud = {
            "documento": d["id"],
            "instruccion": ("Cada L*.txt es la salida de UN sistema de OCR "
                            "sobre el MISMO documento. Extrae de cada uno, por "
                            "separado, los campos solicitados. Responde JSON "
                            "{\"L1\": {campo: valor}, ...}; usa null si el "
                            "campo no se puede determinar desde ese texto."),
            "campos": [{"nombre": c["nombre"], "tipo": c["tipo"]}
                       for c in d["campos"]],
        }
        (destino / "solicitud.json").write_text(
            json.dumps(solicitud, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        completos += 1
    mapeo_path.write_text(json.dumps(
        {"_nota": "Mapeo etiqueta ciega → carril real. NO mostrar al extractor "
                  "que trabaje sobre ciego/.",
         "semilla": SEMILLA, "carriles": CARRIL_NOMBRES, "mapeo": mapeo},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"ciego: {completos}/20 documentos empaquetados → {CIEGO}")
    print(f"ciego: mapeo APARTE en {mapeo_path} (no entregarlo al extractor)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", action="store_true")
    parser.add_argument("--carriles", action="store_true")
    parser.add_argument("--ciego", action="store_true")
    parser.add_argument("--limite", type=int, default=None,
                        help="máx. docs de legere en esta corrida (tandas)")
    parser.add_argument("--rehacer", action="store_true")
    args = parser.parse_args()
    todas = not (args.corpus or args.carriles or args.ciego)
    if args.corpus or todas:
        etapa_corpus(args.rehacer)
    if args.carriles or todas:
        etapa_carriles(args.rehacer, args.limite)
    if args.ciego or todas:
        etapa_ciego(args.rehacer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
