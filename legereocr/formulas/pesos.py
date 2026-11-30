"""Pesos del decodificador TrOCR de Pix2Text-MFR, extraídos del ONNX a un ``.npz``.

El grafo ONNX publicado no tiene caché de atención: cada paso reevalúa todo el prefijo
y las proyecciones K/V de la memoria del codificador (578 vectores), lo que vuelve
lentas las fórmulas largas. Con los mismos pesos, un decodificador de 6 capas y 256
dimensiones con caché K/V cuesta una fracción en numpy.

La extracción necesita el paquete ``onnx`` (solo aquí, una vez, al instalar el
modelo); el ``.npz`` resultante se lee con ``allow_pickle=False`` (``cargar_pesos``) y se
verifica contra la huella fijada en ``formulas.modelo`` (``huella_pesos``). Los pesos de las
multiplicaciones no tienen nombre en el grafo: se nombran por el sumando de sesgo
que las sigue (``...q_proj.bias`` -> ``...q_proj.w``).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

CAPAS = 6


def cargar_pesos(origen: str | Path | bytes) -> dict[str, np.ndarray]:
    """Arrays del ``.npz`` (ruta o bytes ya leídos) SIN pickle: un array de objetos se rechaza."""
    fuente = io.BytesIO(origen) if isinstance(origen, bytes) else str(origen)
    with np.load(fuente, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def huella_pesos(pesos: dict[str, np.ndarray]) -> str:
    """SHA-256 del CONTENIDO (nombre, tipo, forma y bytes de cada array, en orden de nombre)."""
    h = hashlib.sha256()
    for nombre in sorted(pesos):
        a = np.ascontiguousarray(pesos[nombre])
        h.update(nombre.encode("utf-8") + b"\0" + a.dtype.str.encode() + b"\0"
                 + repr(a.shape).encode() + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def extraer_pesos(ruta_decoder_onnx: str | Path | bytes, destino_npz: str | Path) -> int:
    """Escribe el ``.npz`` con los pesos nombrados; devuelve cuántos arrays guardó.

    ``ruta_decoder_onnx`` puede ser la ruta o los bytes ya verificados del decodificador.
    """
    import onnx
    from onnx import numpy_helper

    origen = (io.BytesIO(ruta_decoder_onnx) if isinstance(ruta_decoder_onnx, bytes)
              else str(ruta_decoder_onnx))
    grafo = onnx.load(origen).graph
    ini = {i.name: numpy_helper.to_array(i) for i in grafo.initializer}
    consumidores: dict[str, list] = {}
    for n in grafo.node:
        for e in n.input:
            consumidores.setdefault(e, []).append(n)
    pesos = {n: a.astype(np.float32) for n, a in ini.items()
             if n.startswith("decoder.model.decoder.")}
    for n in grafo.node:
        if n.op_type != "MatMul":
            continue
        w = next((e for e in n.input if e in ini and ini[e].ndim == 2), None)
        if w is None:
            continue
        sig = consumidores.get(n.output[0], [])
        nombre = None
        for s in sig:
            if s.op_type == "Add":
                otro = next((e for e in s.input if e != n.output[0]), "")
                if otro.endswith(".bias") and otro in ini:
                    nombre = otro[:-len(".bias")] + ".w"
        if nombre is None and any(o == "logits" for o in n.output):
            nombre = "salida.w"
        if nombre is None:
            continue
        pesos[nombre] = ini[w].astype(np.float32)
    np.savez(str(destino_npz), **pesos)
    return len(pesos)


class DecodificadorNumpy:
    """Decodificador autorregresivo con caché K/V (post-LN, ReLU, atención cruzada)."""

    CABEZAS = 8

    def __init__(self, pesos: str | Path | dict[str, np.ndarray]):
        self.p = pesos if isinstance(pesos, dict) else cargar_pesos(pesos)
        p = self.p
        self.emb = p["decoder.model.decoder.embed_tokens.weight"]
        self.pos = p["decoder.model.decoder.embed_positions.weight"]
        self.d = self.emb.shape[1]
        self.dh = self.d // self.CABEZAS

    @staticmethod
    def _ln(x, g, b):
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-5) * g + b

    def _l(self, i: int, nom: str):
        return self.p[f"decoder.model.decoder.layers.{i}.{nom}"]

    def _lin(self, i, mod, x):
        return x @ self._l(i, f"{mod}.w") + self._l(i, f"{mod}.bias")

    def iniciar(self, memoria: np.ndarray) -> dict:
        """Prepara la caché: K/V cruzados de la memoria (una sola vez por imagen)."""
        mem = memoria[0]
        h, dh = self.CABEZAS, self.dh
        cruz = []
        for i in range(CAPAS):
            k = self._lin(i, "encoder_attn.k_proj", mem).reshape(-1, h, dh).transpose(1, 0, 2)
            v = self._lin(i, "encoder_attn.v_proj", mem).reshape(-1, h, dh).transpose(1, 0, 2)
            cruz.append((k, v))
        return {"cruz": cruz, "k": [None] * CAPAS, "v": [None] * CAPAS, "t": 0}

    def paso(self, token: int, est: dict) -> np.ndarray:
        """Logits del siguiente token dado el actual; actualiza la caché ``est``."""
        h, dh = self.CABEZAS, self.dh
        t = est["t"]
        x = self.emb[token] * np.sqrt(self.d) + self.pos[t + 2]
        x = self._ln(x, self.p["decoder.model.decoder.layernorm_embedding.weight"],
                     self.p["decoder.model.decoder.layernorm_embedding.bias"])
        esc = dh ** -0.5
        for i in range(CAPAS):
            q = (self._lin(i, "self_attn.q_proj", x) * esc).reshape(h, 1, dh)
            k = self._lin(i, "self_attn.k_proj", x).reshape(h, 1, dh)
            v = self._lin(i, "self_attn.v_proj", x).reshape(h, 1, dh)
            est["k"][i] = k if est["k"][i] is None else np.concatenate([est["k"][i], k], 1)
            est["v"][i] = v if est["v"][i] is None else np.concatenate([est["v"][i], v], 1)
            a = self._atender(q, est["k"][i], est["v"][i])
            x = self._ln(x + self._lin(i, "self_attn.out_proj", a),
                         self._l(i, "self_attn_layer_norm.weight"), self._l(i, "self_attn_layer_norm.bias"))
            q = (self._lin(i, "encoder_attn.q_proj", x) * esc).reshape(h, 1, dh)
            kc, vc = est["cruz"][i]
            a = self._atender(q, kc, vc)
            x = self._ln(x + self._lin(i, "encoder_attn.out_proj", a),
                         self._l(i, "encoder_attn_layer_norm.weight"), self._l(i, "encoder_attn_layer_norm.bias"))
            f = np.maximum(self._lin(i, "fc1", x), 0)
            x = self._ln(x + self._lin(i, "fc2", f),
                         self._l(i, "final_layer_norm.weight"), self._l(i, "final_layer_norm.bias"))
        est["t"] = t + 1
        return x @ self.p["salida.w"]

    @staticmethod
    def _atender(q, k, v):
        s = q @ k.transpose(0, 2, 1)                  # [h,1,T]
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        w = e / e.sum(-1, keepdims=True)
        return (w @ v).reshape(-1)                    # [d]


# --------------------------------------------------------------------------
# Grafo ONNX de UN paso del decodificador (con caché K/V de entrada y salida).
# numpy sirve de referencia exacta, pero su matmul multihilo (OpenBLAS) se vuelve
# 30x más lento en un servidor cargado; ONNX Runtime con un solo hilo no.
# --------------------------------------------------------------------------

def construir_grafo_paso(ruta_npz: str | Path, destino_onnx: str | Path) -> None:
    """Escribe ``destino_onnx``: entrada ``x`` [1,256] (embedding ya sumado y normalizado),
    ``pk_i``/``pv_i`` [8,T,32] y ``ck_i``/``cv_i`` [8,M,32]; salidas ``logits`` y ``nk_i``/``nv_i``."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    p = cargar_pesos(ruta_npz)
    d, h = p["decoder.model.decoder.embed_tokens.weight"].shape[1], DecodificadorNumpy.CABEZAS
    dh = d // h
    nodos, ini, entradas, salidas = [], [], [], []

    def const(nombre, arr):
        ini.append(numpy_helper.from_array(np.asarray(arr), nombre))
        return nombre

    def nodo(op, ins, nombre, **at):
        nodos.append(helper.make_node(op, ins, [nombre], name=nombre, **at))
        return nombre

    f32 = TensorProto.FLOAT
    entradas.append(helper.make_tensor_value_info("x", f32, [1, d]))
    forma_cab = const("forma_cab", np.array([1, h, dh], np.int64))
    forma_pl = const("forma_pl", np.array([1, d], np.int64))
    esc = const("esc", np.array(dh ** -0.5, np.float32))

    def lineal(x, i, mod, pre):
        w = const(f"{pre}{mod}_w", p[f"decoder.model.decoder.layers.{i}.{mod}.w"])
        b = const(f"{pre}{mod}_b", p[f"decoder.model.decoder.layers.{i}.{mod}.bias"])
        return nodo("Add", [nodo("MatMul", [x, w], f"{pre}{mod}_mm"), b], f"{pre}{mod}_y")

    def cabezas(x, nom):
        r = nodo("Reshape", [x, forma_cab], nom + "_r")
        return nodo("Transpose", [r, ], nom + "_t", perm=[1, 0, 2])

    def atencion(q, k, v, nom):
        kt = nodo("Transpose", [k], nom + "_kt", perm=[0, 2, 1])
        s = nodo("MatMul", [q, kt], nom + "_s")
        w = nodo("Softmax", [s], nom + "_w", axis=-1)
        c = nodo("MatMul", [w, v], nom + "_c")
        ct = nodo("Transpose", [c], nom + "_ct", perm=[1, 0, 2])
        return nodo("Reshape", [ct, forma_pl], nom + "_o")

    def norma(x, i, mod, nom):
        g = const(f"{nom}_g", p[f"decoder.model.decoder.layers.{i}.{mod}.weight"])
        b = const(f"{nom}_b", p[f"decoder.model.decoder.layers.{i}.{mod}.bias"])
        return nodo("LayerNormalization", [x, g, b], nom, axis=-1, epsilon=1e-5)

    x = "x"
    for i in range(CAPAS):
        for pre in ("pk", "pv"):
            entradas.append(helper.make_tensor_value_info(f"{pre}_{i}", f32, [h, "T", dh]))
        for pre in ("ck", "cv"):
            entradas.append(helper.make_tensor_value_info(f"{pre}_{i}", f32, [h, "M", dh]))
        a = f"c{i}_a_"
        q = nodo("Mul", [lineal(x, i, "self_attn.q_proj", a), esc], a + "q_esc")
        q = cabezas(q, a + "q")
        k = cabezas(lineal(x, i, "self_attn.k_proj", a), a + "k")
        v = cabezas(lineal(x, i, "self_attn.v_proj", a), a + "v")
        nk = nodo("Concat", [f"pk_{i}", k], f"nk_{i}", axis=1)
        nv = nodo("Concat", [f"pv_{i}", v], f"nv_{i}", axis=1)
        for nom in (nk, nv):
            salidas.append(helper.make_tensor_value_info(nom, f32, [h, "T1", dh]))
        o = lineal(atencion(q, nk, nv, a + "at"), i, "self_attn.out_proj", a + "o_")
        x = norma(nodo("Add", [x, o], a + "res"), i, "self_attn_layer_norm", a + "ln")
        b = f"c{i}_b_"
        q = nodo("Mul", [lineal(x, i, "encoder_attn.q_proj", b), esc], b + "q_esc")
        q = cabezas(q, b + "q")
        o = lineal(atencion(q, f"ck_{i}", f"cv_{i}", b + "at"), i, "encoder_attn.out_proj", b + "o_")
        x = norma(nodo("Add", [x, o], b + "res"), i, "encoder_attn_layer_norm", b + "ln")
        f = f"c{i}_f_"
        r = nodo("Relu", [lineal(x, i, "fc1", f)], f + "relu")
        x = norma(nodo("Add", [x, lineal(r, i, "fc2", f)], f + "res"), i, "final_layer_norm", f + "ln")
    sw = const("salida_w", p["salida.w"])
    nodo("MatMul", [x, sw], "logits")
    salidas.insert(0, helper.make_tensor_value_info("logits", f32, [1, p["salida.w"].shape[1]]))
    grafo = helper.make_graph(nodos, "paso_decodificador", entradas, salidas, ini)
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 9
    onnx.checker.check_model(modelo)
    onnx.save(modelo, str(destino_onnx))


class DecodificadorOrt(DecodificadorNumpy):
    """Mismo decodificador, con el paso ejecutado por ONNX Runtime (1 hilo, caché K/V)."""

    def __init__(self, pesos: str | Path | dict[str, np.ndarray], paso_onnx: str | Path | bytes):
        """``paso_onnx``: ruta o, para cargar sin ventana TOCTOU, los bytes ya verificados."""
        super().__init__(pesos)
        import onnxruntime as ort

        from legereocr.motores.sesiones import abrir_sesion_bytes

        from legereocr.motores.sesiones import _opciones_ligeras

        op = _opciones_ligeras(ort)
        op.intra_op_num_threads = 1
        op.inter_op_num_threads = 1
        op.log_severity_level = 3
        if isinstance(paso_onnx, bytes):
            self._s = abrir_sesion_bytes(paso_onnx, op)
        else:
            self._s = ort.InferenceSession(str(paso_onnx), op, providers=["CPUExecutionProvider"])
        self._gl = self.p["decoder.model.decoder.layernorm_embedding.weight"]
        self._bl = self.p["decoder.model.decoder.layernorm_embedding.bias"]

    def iniciar(self, memoria: np.ndarray) -> dict:
        est = super().iniciar(memoria)
        h, dh = self.CABEZAS, self.dh
        est["k"] = [np.zeros((h, 0, dh), np.float32) for _ in range(CAPAS)]
        est["v"] = [np.zeros((h, 0, dh), np.float32) for _ in range(CAPAS)]
        est["cruz"] = [(np.ascontiguousarray(k), np.ascontiguousarray(v)) for k, v in est["cruz"]]
        return est

    def paso(self, token: int, est: dict) -> np.ndarray:
        x = self.emb[token] * np.sqrt(self.d) + self.pos[est["t"] + 2]
        x = self._ln(x, self._gl, self._bl).astype(np.float32)[None]
        ent = {"x": x}
        for i in range(CAPAS):
            ent[f"pk_{i}"], ent[f"pv_{i}"] = est["k"][i], est["v"][i]
            ent[f"ck_{i}"], ent[f"cv_{i}"] = est["cruz"][i]
        sal = self._s.run(None, ent)
        for i in range(CAPAS):
            est["k"][i], est["v"][i] = sal[1 + 2 * i], sal[2 + 2 * i]
        est["t"] += 1
        return sal[0][0]
