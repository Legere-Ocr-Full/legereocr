"""Dataclasses canónicas del pipeline: el vocabulario común entre todos los módulos.

Contrato congelado: añadir campos opcionales (con default) sí, romper no.
``Bloque`` y ``Campo`` son la capa relacional: campos
NUEVOS y OPCIONALES de ``Pagina`` que ``legereocr.relaciones.extraer`` rellena
tras el pipeline — un consumidor del JSON canónico previo no nota nada.
"""

from dataclasses import dataclass, field

from legereocr._ingles_tipos import (_BloqueEn, _CampoEn, _DocumentoEn, _FormulaEn, _LineaEn, _PaginaEn,
                                     _PalabraEn, _TransformacionEn)

# guion ASCII, guion Unicode y guion blando (via chr(): U+00AD es invisible
# en un editor) — misma terna que post.fusion, para el des-guionado de bloque
_GUIONES = ("-", chr(0x2010), chr(0x2011), chr(0x00AD))


@dataclass
class Palabra(_PalabraEn):
    texto: str
    caja: tuple[float, float, float, float]   # x0,y0,x1,y1 en píxeles de la imagen CORREGIDA
    confianza: float


@dataclass
class Linea(_LineaEn):
    texto: str
    caja: tuple[float, float, float, float]
    confianza: float                           # media de caracteres CTC
    palabras: list[Palabra]                    # puede ser [] hasta tener posiciones CTC
    orden: int = -1                            # asignado por post.orden


@dataclass
class Bloque(_BloqueEn):
    """Grupo de líneas que van juntas (capa relacional nivel 1).

    ``tipo``: "parrafo" | "titulo" | "lista" | "campo_formulario" | "tabla"
    (heurística geométrica de ``relaciones.bloques``; "tabla" aquí es solo el
    TIPO del bloque — la estructura celda a celda la aporta el módulo de
    tablas, nivel 3). ``lineas`` referencia las mismas ``Linea`` de
    ``Pagina.lineas`` (no copias). ``caja`` es la envolvente de sus líneas.
    """

    tipo: str
    caja: tuple[float, float, float, float]
    lineas: list[Linea]

    def texto(self) -> str:
        """Texto del bloque: fluido si es párrafo, una línea visual por renglón si no.

        Párrafo: las líneas se unen con espacio y se DES-GUIONA entre ellas
        (línea que termina en guion tras letra + siguiente que empieza en
        minúscula → se pegan sin el guion). Resto de tipos: cada línea en su
        renglón, y dos líneas de la MISMA fila visual (centros a menos de
        media altura) se unen con un espacio — la pareja etiqueta/valor de un
        formulario no se parte en dos renglones.
        """
        if not self.lineas:
            return ""
        if self.tipo == "parrafo":
            return _texto_fluido([linea.texto for linea in self.lineas])
        renglones: list[str] = []
        previa: Linea | None = None
        for linea in self.lineas:
            if previa is not None and _misma_fila(previa, linea):
                renglones[-1] = f"{renglones[-1]} {linea.texto}".strip()
            else:
                renglones.append(linea.texto)
            previa = linea
        return "\n".join(renglones)


def _misma_fila(a: Linea, b: Linea) -> bool:
    centro_a = (a.caja[1] + a.caja[3]) / 2
    centro_b = (b.caja[1] + b.caja[3]) / 2
    alto = max(a.caja[3] - a.caja[1], b.caja[3] - b.caja[1])
    return alto > 0 and abs(centro_b - centro_a) <= 0.5 * alto


def _texto_fluido(textos: list[str]) -> str:
    """Une renglones en texto corrido con des-guionado conservador entre líneas."""
    resultado = ""
    for texto in textos:
        pedazo = texto.strip()
        if not pedazo:
            continue
        resultado = _unir_renglones(resultado, pedazo)
    return resultado


def _unir_renglones(previo: str, pedazo: str) -> str:
    """Une dos renglones seguidos: «dere-» + «cho» → «derecho»; el guion de un compuesto o de un rango se queda y
    pega («Al-» + «Haymann» → «Al-Haymann», «153-» + «160» → «153-160»)."""
    if not previo or not pedazo:
        return previo or pedazo
    if len(previo) >= 2 and previo.endswith(_GUIONES) and previo[-2].isalnum():
        if previo[-2].isalpha() and pedazo[0].isalpha() and pedazo[0].islower():
            return previo[:-1] + pedazo
        if (previo[-2].isalpha() and pedazo[0].isupper()) or (previo[-2].isdigit() and pedazo[0].isdigit()):
            return previo + pedazo
    return f"{previo} {pedazo}"


@dataclass
class Campo(_CampoEn):
    """Pareja etiqueta → valor detectada por geometría (nivel 2)."""

    etiqueta: str
    valor: str
    caja_etiqueta: tuple[float, float, float, float]
    caja_valor: tuple[float, float, float, float]
    confianza: float
    # Opcionales: solo los rellena un paquete de dominio (``Legere(dominio=...)``).
    tipo: str | None = None               # tipo de campo reconocido ("nit", "fecha"...)
    valido: bool | None = None            # el validador del dominio confirma el valor
    corregido: bool = False               # el valor fue corregido por el dominio
    valor_original: str | None = None     # texto leído por el OCR, si se corrigió


@dataclass
class Formula(_FormulaEn):
    """Fórmula matemática reconocida a LaTeX (módulo opcional ``legereocr.formulas``).

    Equivale a un bloque de tipo "formula": ``caja`` en px de la imagen CORREGIDA,
    ``latex`` sin delimitadores (``$$`` los pone el Markdown), ``confianza`` = media de la
    probabilidad de los tokens, ``origen`` = región de layout que la propuso.
    """

    latex: str
    caja: tuple[float, float, float, float]
    confianza: float
    origen: str = "formula"


@dataclass
class Transformacion(_TransformacionEn):                          # imagen original → corregida
    rotacion: int = 0                          # 0/90/180/270 (sentido horario aplicado)
    deskew_grados: float = 0.0
    escala: float = 1.0
    # False: la corrección fue no paramétrica (foto aplanada con UVDoc/perspectiva): NO existe
    # mapeo inverso hacia el original; las salidas deben usar la imagen corregida como base.
    invertible: bool = True


@dataclass
class Pagina(_PaginaEn):
    indice: int                                # 0-based
    ancho: int                                 # px de la imagen corregida
    alto: int
    lineas: list[Linea]
    transformacion: Transformacion
    origen_texto: str = "ocr"                  # "ocr" | "nativo" (capa de texto del PDF)
    diagnostico: dict = field(default_factory=dict)
    tiempo_ms: float = 0.0
    # Capa relacional — opcionales: [] hasta que relaciones.extraer
    # los rellene (Legere.analizar lo hace por defecto). Contrato intacto.
    bloques: list[Bloque] = field(default_factory=list)
    campos: list[Campo] = field(default_factory=list)
    # Fórmulas a LaTeX (opt-in, ``Legere.analizar(formulas=True)``): [] si no se pidió.
    formulas: list[Formula] = field(default_factory=list)
    # Control de calidad (``legereocr.calidad``): puntaje 0-1, causas, recomendación, huella.
    # {} si no se evaluó (páginas armadas a mano, JSON ajeno).
    calidad: dict = field(default_factory=dict)
    # Idioma de la escritura detectado por página cuando el idioma automático cambió el reconocedor (``"zh"``);
    # ``None`` = se leyó con el reconocedor pedido. Opcional: añadir, no romper.
    idioma_detectado: str | None = None


@dataclass
class Documento(_DocumentoEn):
    paginas: list[Pagina]
    ruta: str
    version_pipeline: str
    # Diagnóstico del documento (opcional): ``calidad`` (resumen del control de calidad:
    # re-escanear, en blanco, duplicadas) y ``firmas`` (firmas digitales del PDF de origen).
    diagnostico: dict = field(default_factory=dict)


# Nombres en inglés (la MISMA clase, no una subclase): ``isinstance``, pickle e igualdad no cambian.
Word = Palabra
Line = Linea
Block = Bloque
Field = Campo
Transform = Transformacion
Page = Pagina
Document = Documento
