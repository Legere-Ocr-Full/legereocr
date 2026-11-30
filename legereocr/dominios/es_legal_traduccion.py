"""Glosario de traducción en->es del dominio es-legal: contratación estatal colombiana.

Cada clave es una forma inglesa habitual (o varias, para el mismo concepto) y su valor, el término establecido en
la contratación pública colombiana (Ley 80 de 1993, Ley 1150 de 2007, Decreto 1082 de 2015). Valor ``"término"`` o
``("término", "m"|"f")`` cuando el género no se deduce de la terminación. ``legereocr.traduccion`` lo entra al texto
por marcadores (igual que las cifras) y corrige el artículo que el modelo puso delante.

Criterio de construcción (para no sobreajustar): se redactó de memoria, a partir del vocabulario a priori de la
contratación pública colombiana, ANTES de mirar las salidas del traductor sobre ningún banco de medición; no se
retocó después con los errores observados. Solo hay frases propias del dominio: nada de palabras genéricas
(«contract», «award», «bond») cuya traducción depende del contexto. Se busca sin distinguir mayúsculas y con
plural regular («start records»).
"""
from __future__ import annotations

# (formas inglesas) -> término español [, género]
_GRUPOS: tuple[tuple[tuple[str, ...], str, str | None], ...] = (
    # --- partes y roles
    (("contracting entity", "contracting authority", "procuring entity", "awarding authority", "contracting body",
      "contracting agency"), "entidad contratante", "f"),
    (("contractor's legal representative", "legal representative of the contractor"), "representante legal del contratista", "m"),
    (("legal representative",), "representante legal", "m"),
    (("successful bidder", "awardee", "winning bidder"), "adjudicatario", "m"),
    (("bidder", "tenderer", "proponent"), "proponente", "m"),
    (("subcontractor",), "subcontratista", None),
    (("temporary union", "temporary joint venture"), "unión temporal", "f"),
    (("consortium",), "consorcio", "m"),
    (("contract supervisor", "supervisor of the contract", "contract administrator"), "supervisor del contrato", "m"),
    (("independent supervisor", "external supervisor", "oversight consultant", "project overseer"), "interventor", "m"),
    (("contract oversight", "independent oversight", "external oversight"), "interventoría", "f"),
    (("surety company", "insurance carrier", "insurer"), "aseguradora", "f"),
    (("public servant", "public official"), "servidor público", "m"),
    (("evaluation committee", "evaluating committee"), "comité evaluador", "m"),
    (("comptroller general's office", "office of the comptroller general", "comptroller's office"),
     "Contraloría General", "f"),
    (("attorney general's office", "office of the inspector general", "inspector general's office"),
     "Procuraduría General", "f"),
    (("mayor's office", "city hall", "town hall"), "Alcaldía", "f"),
    (("governor's office",), "Gobernación", "f"),
    # --- documentos del contrato
    (("start record", "start certificate", "commencement record", "commencement certificate", "start-up record",
      "start-up certificate", "kick-off record", "minutes of commencement", "minutes of the start", "start minutes",
      "initiation minutes", "minutes of initiation"), "acta de inicio", "f"),
    (("settlement record", "settlement certificate", "liquidation record", "liquidation certificate",
      "final settlement record", "minutes of settlement", "settlement minutes", "minutes of liquidation"),
     "acta de liquidación", "f"),
    (("termination record", "termination minutes", "minutes of termination", "completion record"),
     "acta de terminación", "f"),
    (("delivery and acceptance record", "delivery and acceptance certificate", "acceptance record",
      "handover record", "minutes of delivery and acceptance", "receipt and acceptance record"),
     "acta de recibo", "f"),
    (("suspension record", "minutes of suspension", "suspension minutes"), "acta de suspensión", "f"),
    (("restart record", "resumption record", "minutes of restart", "minutes of resumption"), "acta de reinicio", "f"),
    (("supervision report", "oversight report"), "informe de supervisión", "m"),
    (("tender documents", "bidding documents", "bidding terms", "tender specifications", "terms of the tender"),
     "pliego de condiciones", "m"),
    (("preliminary studies", "preliminary study", "prior studies"), "estudios previos", "m"),
    (("market study", "market analysis study"), "estudio de mercado", "m"),
    (("evaluation report",), "informe de evaluación", "m"),
    (("addendum", "addenda"), "adenda", "f"),
    (("contract amendment", "amendment to the contract", "contractual amendment", "modification agreement",
      "contract modification agreement"), "otrosí", "m"),
    (("award resolution", "resolution of award", "award decision"), "resolución de adjudicación", "f"),
    (("budget availability certificate", "certificate of budget availability", "budgetary availability certificate",
      "certificate of budgetary availability"), "certificado de disponibilidad presupuestal", "m"),
    (("budget commitment", "budget registration", "budget commitment record", "budgetary commitment"),
     "registro presupuestal", "m"),
    (("certificate of existence and legal representation", "chamber of commerce certificate",
      "certificate of incorporation and legal representation"), "certificado de existencia y representación legal", "m"),
    (("single tax registry", "unified tax registry"), "Registro Único Tributario", "m"),
    (("insurance policy", "insurance policies"), "póliza de seguro", "f"),
    (("payment order",), "orden de pago", "f"),
    # --- garantías
    (("performance bond", "performance guarantee", "performance security", "compliance guarantee",
      "compliance bond"), "garantía de cumplimiento", "f"),
    (("bid bond", "bid security", "bid guarantee", "tender guarantee", "tender bond"),
     "garantía de seriedad de la oferta", "f"),
    (("advance payment bond", "advance payment guarantee"), "garantía de buen manejo y correcta inversión del anticipo", "f"),
    (("wage and social benefits guarantee", "guarantee of payment of wages and social benefits",
      "labor obligations guarantee"), "garantía de pago de salarios y prestaciones sociales", "f"),
    (("quality guarantee", "quality and proper functioning guarantee", "guarantee of quality of the goods"),
     "garantía de calidad", "f"),
    (("civil liability insurance", "third-party liability insurance", "public liability insurance"),
     "seguro de responsabilidad civil extracontractual", "m"),
    # --- procedimientos
    (("public tender", "public bidding", "open tender", "public competitive bidding"), "licitación pública", "f"),
    (("abbreviated selection", "simplified selection", "shortened selection"), "selección abreviada", "f"),
    (("merit-based competition", "merit-based contest", "competition of merits", "contest of merits",
      "consulting services selection by merit"), "concurso de méritos", "m"),
    (("direct contracting", "direct award", "direct hiring", "sole-source contracting", "single-source contracting"),
     "contratación directa", "f"),
    (("minimum amount procurement", "lowest-value procurement", "minimum-value procurement", "minimum threshold procurement"),
     "contratación de mínima cuantía", "f"),
    (("framework price agreement", "framework agreement", "framework contract"), "acuerdo marco de precios", "m"),
    (("public procurement", "state procurement", "government procurement", "public contracting"),
     "contratación pública", "f"),
    (("interadministrative agreement", "inter-administrative agreement", "inter-agency agreement"),
     "convenio interadministrativo", "m"),
    (("public-private partnership",), "asociación público-privada", "f"),
    (("concession contract", "concession agreement"), "contrato de concesión", "m"),
    (("service provision contract", "services contract", "professional services contract",
      "contract for the provision of services"), "contrato de prestación de servicios", "m"),
    (("works contract", "construction contract", "public works contract"), "contrato de obra", "m"),
    (("supply contract", "goods supply contract"), "contrato de suministro", "m"),
    (("consulting contract", "consultancy contract"), "contrato de consultoría", "m"),
    (("call for bids", "call for tenders", "call for proposals", "invitation to bid"), "convocatoria", "f"),
    (("public hearing", "award hearing"), "audiencia pública", "f"),
    # --- objeto, plazo y valor
    (("purpose of the contract", "object of the contract", "subject matter of the contract", "contract purpose",
      "scope of the contract"), "objeto del contrato", "m"),
    (("execution period", "performance period", "term of execution", "term of performance", "implementation period"),
     "plazo de ejecución", "m"),
    (("contract value", "contract price", "value of the contract", "price of the contract"), "valor del contrato", "m"),
    (("advance payment", "down payment", "advance on the contract"), "anticipo", "m"),
    (("partial payment", "progress payment", "interim payment"), "pago parcial", "m"),
    (("final payment",), "pago final", "m"),
    (("budget item", "budget line", "budget heading", "budgetary item"), "rubro presupuestal", "m"),
    (("budget appropriation", "budgetary appropriation"), "apropiación presupuestal", "f"),
    (("future fiscal years", "future budget years", "future appropriations", "multi-year commitment authorization"),
     "vigencias futuras", "f"),
    (("fiscal year", "budget year"), "vigencia fiscal", "f"),
    (("legal monthly minimum wage", "monthly legal minimum wage", "legal minimum monthly wage",
      "current legal monthly minimum wage"), "salario mínimo mensual legal vigente", "m"),
    (("withholding tax", "tax withholding", "income tax withholding"), "retención en la fuente", "f"),
    (("value added tax", "value-added tax"), "impuesto al valor agregado", "m"),
    (("payroll contributions", "parafiscal contributions", "payroll taxes"), "aportes parafiscales", "m"),
    (("social security contributions", "social security payments"), "aportes a seguridad social", "m"),
    # --- cláusulas y régimen
    (("penalty clause", "liquidated damages clause"), "cláusula penal", "f"),
    (("liquidated damages", "contractual penalty"), "cláusula penal pecuniaria", "f"),
    (("forfeiture clause", "clause of forfeiture", "forfeiture of the contract"), "cláusula de caducidad", "f"),
    (("unilateral termination",), "terminación unilateral", "f"),
    (("unilateral modification",), "modificación unilateral", "f"),
    (("unilateral interpretation",), "interpretación unilateral", "f"),
    (("economic balance of the contract", "financial equilibrium of the contract", "contractual economic equilibrium"),
     "equilibrio económico del contrato", "m"),
    (("contractual imbalance", "economic imbalance of the contract", "breach of the economic balance"),
     "desequilibrio económico del contrato", "m"),
    (("fortuitous event", "act of god", "unforeseeable event"), "caso fortuito", "m"),
    (("force majeure",), "fuerza mayor", "f"),
    (("disqualifications and incompatibilities", "ineligibilities and incompatibilities"),
     "inhabilidades e incompatibilidades", "f"),
    (("disqualification", "ineligibility to contract"), "inhabilidad", "f"),
    (("risk matrix", "risk allocation matrix"), "matriz de riesgos", "f"),
    (("risk allocation",), "asignación de riesgos", "f"),
    (("qualifying requirements", "eligibility requirements", "enabling requirements", "habilitating requirements"),
     "requisitos habilitantes", "m"),
    (("technical proposal", "technical offer"), "propuesta técnica", "f"),
    (("economic proposal", "financial proposal", "price proposal", "financial offer", "price offer"),
     "propuesta económica", "f"),
    (("selection criteria", "award criteria", "evaluation factors", "scoring factors"), "factores de escogencia", "m"),
)


def glosario_traduccion(origen: str = "en", destino: str = "es") -> dict:
    """Glosario ``{forma origen: término}`` o ``{forma origen: (término, género)}`` para ``origen -> destino``.

    Solo en->es; cualquier otro par devuelve ``{}`` (la traducción sigue sin glosario)."""
    if (origen, destino) != ("en", "es"):
        return {}
    res: dict = {}
    for formas, termino, genero in _GRUPOS:
        valor = (termino, genero) if genero else termino
        for forma in formas:
            res[forma] = valor
    return res
