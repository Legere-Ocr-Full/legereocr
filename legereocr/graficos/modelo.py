"""Tipos del lector de gráficos. Atributo DINÁMICO de ``Pagina`` (``pagina.graficos``): el JSON canónico no cambia."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ValorGrafico:
    """Una celda de la tabla leída: ``(categoria, serie, valor)`` con su confianza.

    ``origen``: ``"impreso"`` (etiqueta de dato leída por OCR y verificada contra la geometría), ``"medido"``
    (píxeles + calibración del eje), ``"angulo"`` (sector) o ``"modelo"`` (PP-Chart2Table; ``confianza`` = mínima
    probabilidad de las fichas del número). ``dudoso``: no cuadra o la calibración es pobre;
    ``Grafico.tabla()`` lo omite por defecto (inventar es peor que callar).
    """

    categoria: str
    serie: str
    valor: float
    confianza: float
    origen: str = "medido"
    dudoso: bool = False
    nota: str = ""


@dataclass
class Grafico:
    tipo: str                                   # barras_v | barras_h | sectores | tabla_modelo | desconocido
    caja: tuple[float, float, float, float]     # región analizada en píxeles de la imagen recibida
    valores: list[ValorGrafico] = field(default_factory=list)
    modo: str = ""                              # simple | agrupadas | apiladas (barras)
    series: list[str] = field(default_factory=list)
    categorias: list[str] = field(default_factory=list)
    escala: str = ""                            # lineal | log | impresos | "" (sin calibración)
    confianza: float = 0.0                      # confianza global (0 si no se emite nada)
    avisos: list[str] = field(default_factory=list)
    segundos: float = 0.0
    origen: str = "clasico"                     # clasico (F2) | modelo (PP-Chart2Table, opt-in); ver ``hibrido``

    def tabla(self, incluir_dudosos: bool = False) -> list[list]:
        """``[[categoria, serie, valor], ...]``; sin los valores dudosos salvo ``incluir_dudosos``."""
        return [[v.categoria, v.serie, v.valor] for v in self.valores if incluir_dudosos or not v.dudoso]

    def a_dict(self) -> dict:
        return {"tipo": self.tipo, "modo": self.modo, "escala": self.escala, "confianza": round(self.confianza, 3),
                "caja": [round(float(c), 1) for c in self.caja], "series": self.series,
                "categorias": self.categorias, "avisos": self.avisos, "origen": self.origen,
                "valores": [{"categoria": v.categoria, "serie": v.serie, "valor": v.valor,
                             "confianza": round(v.confianza, 3), "origen": v.origen, "dudoso": v.dudoso,
                             "nota": v.nota} for v in self.valores]}
