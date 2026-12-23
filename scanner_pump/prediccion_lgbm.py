"""Predicción de 10 días con LightGBM, en paralelo con la actual (k-NN) para compararlas con días reales.

No cambia ``scanner_pump.prediccion`` ni lo que muestra la web: guarda sus monedas en ``datos/prediccion_lgbm/``.

**Qué busca.** Lo mismo que la Predicción actual: monedas que aún no explotaron (vela diaria de menos de 10 % de
mínimo a máximo) que al día siguiente exploten y suban +50 % en los 10 días siguientes.

**Qué cambia.** El orden lo decide LightGBM (media de 3 semillas) con las 108 variables de la huella y 34 de contexto:
la moneda (rango, retornos, explosiones previas, volumen, antigüedad, distancia a máximos) y el mercado (BTC, cuántas
monedas suben, cuántas explotan y cuántas llegaron a +50 % en los últimos días).

**La confianza.** La puntuación se convierte en probabilidad de llegar a +50 % con lo que pasó con las elegidas de
antes que ya tienen resultado. De las 5 primeras solo se eligen las que llegan a ``CONFIANZA_MIN``: puede haber días
con menos de 5 monedas, o con ninguna.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import lightgbm as lgb
import numpy as np

from . import prediccion as P
from .prediccion_1d import base_normalizada

VERSION = 1
SEMILLAS = (0, 1, 2)
ARBOLES = 300
PRIMERAS = 5
CONFIANZA_MIN = 0.10  # probabilidad mínima de llegar a +50 % en 10 días
MIN_CALIBRAR = 300  # elegidas con resultado que hacen falta para fiarse de la calibración
OBJETIVO_VENTA, STOP = 0.50, 0.20
COMISION = {"spot": 0.2, "futures": 0.1}  # % ida y vuelta
VENTANA = P.VENTANA_DIAS * P.DIA_MS
BASE_PANEL = P.DESDE_CACHE + P.DIA_MS  # cierre de la primera vela diaria de la caché

CONTEXTO = [
    "c_rng1", "c_ret1", "c_ret3", "c_ret7", "c_ret30", "c_exp7", "c_exp30", "c_exp90", "c_dias_desde_exp", "c_hits180",
    "c_vol_ratio", "c_vol_ratio3", "c_vol_rank", "c_dist90", "c_dist_ath", "c_edad", "c_logvol", "c_rel_btc1",
    "c_rel_btc7", "c_es_futuros", "c_tiene_futuros", "btc_ret1", "btc_ret3", "btc_ret7", "btc_ret30", "btc_rng1",
    "amplitud1", "amplitud7", "calor0", "mercado_ret7", "tasa_50_reciente", "calor3", "tasa_50_7d", "dia_semana",
]


# --- Contexto -------------------------------------------------------------------------------------------

def _panel(carpeta: Path, pares: list[str]) -> tuple[np.ndarray, ...]:
    """Velas diarias (cierre 00:00 UTC) de cada par: open, high, low, close y volumen en USDT (pares × días)."""
    datos = [P.leer_cache(carpeta / f"{p}.npz") for p in pares]
    ultimo = max((int(t[-1]) for t, _ in datos if len(t)), default=P.DESDE_CACHE)
    dias = (ultimo - BASE_PANEL) // P.DIA_MS + 2
    o, h, l, c, q = (np.full((len(pares), dias), np.nan) for _ in range(5))
    for i, (t, v) in enumerate(datos):
        if not len(t):
            continue
        v = v.astype(np.float64)
        columna, ini = np.unique((t - P.DESDE_CACHE) // P.DIA_MS, return_index=True)
        fin = np.r_[ini[1:], len(t)]
        k = fin - ini >= 6
        j = columna[k]
        o[i, j], c[i, j] = v[ini, 0][k], v[fin - 1, 3][k]
        h[i, j] = np.maximum.reduceat(v[:, 1], ini)[k]
        l[i, j] = np.minimum.reduceat(v[:, 2], ini)[k]
        q[i, j] = np.add.reduceat(v[:, 4] * v[:, 3], ini)[k]
    return o, h, l, c, q


def _suma(x: np.ndarray, n: int) -> np.ndarray:
    """Suma de las últimas ``n`` columnas, contando los huecos como cero."""
    s = np.cumsum(np.nan_to_num(x), axis=1)
    out = s.copy()
    out[:, n:] = s[:, n:] - s[:, :-n]
    return out


def _antes(x: np.ndarray, n: int) -> np.ndarray:
    """La misma tabla ``n`` días antes."""
    out = np.full_like(x, np.nan)
    out[:, n:] = x[:, :-n]
    return out


def contexto(carpeta: Path, pares: list[str], par: np.ndarray, dia: np.ndarray) -> np.ndarray:
    """Las 34 variables de contexto de cada situación (``par``, cierre en ``dia``), con lo que se sabía en ``dia``."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")  # medias de días sin datos
        o, h, l, c, q = _panel(carpeta, pares)
        n, dias = c.shape
        rango, ret = (h / l - 1) * 100, c / o - 1
        r3, r7, r30 = (c / _antes(c, k) - 1 for k in (3, 7, 30))
        exploto = np.where(np.isnan(rango), np.nan, rango >= P.EXPLOSION)
        # ¿llegó a +50 % en los 10 días siguientes? Se sabe 10 días después: en la columna j va el resultado de j - 10
        max10 = np.full_like(c, np.nan)
        for k in range(10):
            max10 = np.fmax(max10, _antes(h, k) if k else h)
        cierre10 = _antes(c, 10)
        llego = np.where(np.isnan(cierre10), np.nan, max10 / cierre10 >= 1 + P.OBJETIVO / 100)

        desde_exp, ultima = np.empty_like(c), np.full(n, -10_000)
        vol_mes, max90, puesto_vol = (np.full_like(c, np.nan) for _ in range(3))
        for j in range(dias):
            ultima[exploto[:, j] == 1] = j
            desde_exp[:, j] = np.minimum(j - ultima, 365)
            if j:
                vol_mes[:, j] = np.nanmedian(q[:, max(0, j - 30):j], axis=1)
            max90[:, j] = np.nanmax(h[:, max(0, j - 89):j + 1], axis=1)
            hay = np.isfinite(q[:, j])
            if hay.sum() > 1:
                puesto_vol[hay, j] = q[hay, j].argsort().argsort() / (hay.sum() - 1)
        max_todo = np.fmax.accumulate(np.nan_to_num(h, nan=-np.inf), axis=1)
        edad = np.arange(dias)[None, :] - np.argmax(np.isfinite(c), axis=1)[:, None]

        tabla = {
            "c_rng1": rango, "c_ret1": ret, "c_ret3": r3, "c_ret7": r7, "c_ret30": r30,
            "c_exp7": _suma(exploto, 7), "c_exp30": _suma(exploto, 30), "c_exp90": _suma(exploto, 90),
            "c_dias_desde_exp": desde_exp, "c_hits180": _suma(llego, 170),
            "c_vol_ratio": q / vol_mes, "c_vol_ratio3": _suma(q, 3) / 3 / vol_mes, "c_vol_rank": puesto_vol,
            "c_dist90": c / max90 - 1, "c_dist_ath": c / max_todo - 1, "c_edad": edad, "c_logvol": np.log10(q + 1),
        }
        parte = lambda x: np.nansum(x, axis=0) / np.isfinite(x).sum(axis=0)
        suben = lambda x: np.nansum(x > 0, axis=0) / np.isfinite(x).sum(axis=0)
        media_movil = lambda x, k: np.convolve(np.nan_to_num(x), np.ones(k) / k)[:dias]
        calor, tasa = parte(exploto), np.nanmean(llego, axis=0)
        nada = np.full(dias, np.nan)
        b = next((pares.index(p) for p in ("spot/BTCUSDT", "futures/BTCUSDT") if p in pares), None)
        btc = lambda x: nada if b is None else x[b]
        mercado = {
            "btc_ret1": btc(ret), "btc_ret3": btc(r3), "btc_ret7": btc(r7), "btc_ret30": btc(r30), "btc_rng1": btc(rango),
            "amplitud1": suben(ret), "amplitud7": suben(r7), "calor0": calor, "mercado_ret7": np.nanmedian(r7, axis=0),
            "tasa_50_reciente": tasa, "calor3": media_movil(calor, 3), "tasa_50_7d": media_movil(tasa, 7),
        }
        par, dia = np.asarray(par, int), np.asarray(dia, np.int64)
        j = ((dia - BASE_PANEL) // P.DIA_MS).astype(int)
        futuros = {p.split("/")[1] for p in pares if p.startswith("futures/")}
        col = {k: x[par, j] for k, x in tabla.items()} | {k: x[j] for k, x in mercado.items()}
        col["c_rel_btc1"] = col["c_ret1"] - col["btc_ret1"]
        col["c_rel_btc7"] = col["c_ret7"] - col["btc_ret7"]
        col["c_es_futuros"] = np.array([p.startswith("futures/") for p in pares], float)[par]
        col["c_tiene_futuros"] = np.array([p.split("/")[1] in futuros for p in pares], float)[par]
        col["dia_semana"] = (dia // P.DIA_MS + 3) % 7  # 0 = lunes
        x = np.column_stack([col[k] for k in CONTEXTO]).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x


# --- Modelo ---------------------------------------------------------------------------------------------

def entrenar(x: np.ndarray, y: np.ndarray, arboles: int = ARBOLES) -> list[lgb.Booster]:
    """Un LightGBM por semilla (lista vacía si no hay ejemplos de las dos clases)."""
    if y.sum() < 2 or y.sum() > len(y) - 2:
        return []
    datos = lgb.Dataset(x, y.astype(np.float32), params={"max_bin": 63, "verbose": -1}, free_raw_data=False)
    base = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": min(200, max(5, len(y) // 20)),
            "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "max_bin": 63, "verbose": -1}
    return [lgb.train({**base, "seed": s}, datos, num_boost_round=arboles) for s in SEMILLAS]


def puntuar(modelos: list[lgb.Booster], x: np.ndarray) -> np.ndarray:
    return np.mean([m.predict(x) for m in modelos], axis=0)


def _entrenables(rejilla: P.Rejilla, hasta: int) -> np.ndarray:
    """Situaciones cuyo resultado a 10 días ya se conocía en ``hasta``."""
    return np.flatnonzero(np.isfinite(rejilla.max10) & np.isfinite(rejilla.manana) & (rejilla.dia + VENTANA <= hasta))


def _primeras(puntos: np.ndarray, simbolos: Sequence[str], n: int) -> list[int]:
    """Posiciones de las ``n`` mejores, una por moneda (1000PEPE y PEPE, o spot y futuros, cuentan como la misma)."""
    vistas, out = set(), []
    for i in np.argsort(-puntos, kind="stable"):
        base = base_normalizada(simbolos[i])
        if base not in vistas:
            vistas.add(base)
            out.append(int(i))
            if len(out) == n:
                break
    return out


# --- Confianza ------------------------------------------------------------------------------------------

class Calibracion:
    """De puntuación a probabilidad de +50 %: regresión isotónica (nunca baja al subir la puntuación)."""

    def __init__(self, puntos: Sequence[float], llego: Sequence[bool]) -> None:
        self.n = len(puntos)
        orden = np.argsort(puntos, kind="stable")
        bloques: list[list[float]] = []  # [media, cuántas, puntuación más alta]
        for i in orden:
            bloques.append([float(llego[i]), 1, float(puntos[i])])
            while len(bloques) > 1 and bloques[-2][0] >= bloques[-1][0]:
                m, k, tope = bloques.pop()
                a = bloques[-1]
                bloques[-1] = [(a[0] * a[1] + m * k) / (a[1] + k), a[1] + k, tope]
        self.topes = np.array([b[2] for b in bloques])
        self.valores = np.array([b[0] for b in bloques])

    def __call__(self, puntos) -> np.ndarray:
        puntos = np.asarray(puntos, float)
        if self.n < MIN_CALIBRAR:
            return np.full(puntos.shape, np.nan)
        return self.valores[np.minimum(np.searchsorted(self.topes, puntos), len(self.valores) - 1)]


def calibrar(historial: list, predicciones: Sequence[dict], hasta: int) -> Calibracion:
    """Con las 5 primeras de cada día ya resueltas en ``hasta``: las de la prueba hacia atrás (``historial``: día,
    puntuación, ¿llegó?) y, desde donde acaba, las publicadas."""
    filas = [(d, s, y) for d, s, y in historial if d + VENTANA + P.DIA_MS <= hasta]
    fin = max((d for d, _, _ in historial), default=0)
    for p in predicciones:
        d = _ms(p["escaneo_utc"])
        if d > fin and d + VENTANA + P.DIA_MS <= hasta:
            filas += [(d, c["puntuacion"], c["max_despues"] >= P.OBJETIVO)
                      for c in p["monedas"][:PRIMERAS] if c.get("max_despues") is not None]
    return Calibracion([f[1] for f in filas], [f[2] for f in filas])


# --- Predicción del día -----------------------------------------------------------------------------------

def _ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)


def _ahora() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def predecir(carpeta: Path, dia: int, rejilla: P.Rejilla, x: np.ndarray, calibracion: Calibracion,
             ahora: Optional[int] = None) -> dict:
    """Las ``TOP`` monedas con más puntuación al cierre de ``dia``; ``elegida`` marca las que pasan el umbral.
    ``x`` son las variables de toda la rejilla (huella + contexto)."""
    sel = _entrenables(rejilla, dia)
    y = P.acierto(rejilla.manana[sel], rejilla.max10[sel])
    out = {"version": VERSION, "modelo": "lightgbm-10d", "fecha": P.etiqueta(dia), "escaneo_utc": P._iso(dia),
           "calculada": P._iso(ahora or _ahora()), "entrenamiento": {"situaciones": len(sel), "acertaron": int(y.sum())},
           "umbral": CONFIANZA_MIN if calibracion.n >= MIN_CALIBRAR else None, "evaluadas": 0, "monedas": []}
    monedas, huellas = P.candidatas(carpeta, dia)
    numero = {p: i for i, p in enumerate(rejilla.pares)}
    con = [i for i, c in enumerate(monedas) if f"{c['mercado']}/{c['simbolo']}" in numero]
    modelos = entrenar(x[sel], y) if con else []
    if not modelos:
        return out
    monedas = [monedas[i] for i in con]
    par = np.array([numero[f"{c['mercado']}/{c['simbolo']}"] for c in monedas])
    puntos = puntuar(modelos, np.hstack([huellas[con], contexto(carpeta, rejilla.pares, par, np.full(len(par), dia))]))
    out["calculada"] = P._iso(ahora or _ahora())  # después de entrenar: a esa hora ya se conoce la lista
    simbolos = [c["simbolo"] for c in monedas]
    out["evaluadas"] = len({base_normalizada(s) for s in simbolos})
    for puesto, i in enumerate(_primeras(puntos, simbolos, P.TOP)):
        prob = float(calibracion(puntos[i]))
        out["monedas"].append({
            **monedas[i], "puntuacion": round(float(puntos[i]), 6), "prob": round(prob, 4) if np.isfinite(prob) else None,
            "elegida": puesto < PRIMERAS and (out["umbral"] is None or prob >= CONFIANZA_MIN)})
    return out


# --- Ganancia por operación ---------------------------------------------------------------------------------

def operar(velas: np.ndarray, entrada: float) -> float:
    """Retorno bruto de entrar a ``entrada``: vende en +50 %, corta en -20 % o cierra al final de ``velas`` (o, h, l, c).
    Si en la misma vela caben las dos cosas cuenta la pérdida; si abre más allá de un nivel sale a la apertura."""
    for o, h, l, _ in velas[:, :4]:
        if l <= entrada * (1 - STOP):
            return min(o / entrada - 1, -STOP)
        if h >= entrada * (1 + OBJETIVO_VENTA):
            return max(o / entrada - 1, OBJETIVO_VENTA)
    return float(velas[-1, 3] / entrada - 1)


# --- Prueba hacia atrás --------------------------------------------------------------------------------------

def probar(carpeta: Path, rejilla: P.Rejilla, x: np.ndarray, desde: str = "2025-01-01",
           calentar: str = "2024-01-01") -> tuple[dict, list]:
    """Mes a mes, sin mirar el futuro: cada mes se entrena y se calibra con lo que ya se sabía al empezar. Los meses
    desde ``calentar`` solo sirven para calibrar. Devuelve el resumen y el historial para calibrar las del día."""
    inicio = _ms(desde + "T00:00:00Z")
    conocida = np.isfinite(rejilla.max10) & np.isfinite(rejilla.manana) & (rejilla.rango < P.QUIETA)
    simbolos = [p.split("/")[1] for p in rejilla.pares]
    llego, ok = rejilla.max10 >= P.OBJETIVO, P.acierto(rejilla.manana, rejilla.max10)
    mes = lambda ms: datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m")
    dias = np.unique(rejilla.dia[conocida & (rejilla.dia >= _ms(calentar + "T00:00:00Z"))])
    historial, filas, base = [], [], []  # filas: día, situación, probabilidad
    for m in sorted({mes(d) for d in dias}):
        a = _ms(m + "-01T00:00:00Z")
        sel = _entrenables(rejilla, a)
        modelos = entrenar(x[sel], ok[sel])
        if not modelos:
            continue
        cal = calibrar(historial, [], a)
        del_mes = []
        for d in (d for d in dias if mes(d) == m):
            hay = np.flatnonzero(conocida & (rejilla.dia == d))
            puntos = puntuar(modelos, x[hay])
            nombres = [simbolos[p] for p in rejilla.par[hay]]
            for k in _primeras(puntos, nombres, PRIMERAS):
                del_mes.append([int(d), round(float(puntos[k]), 6), bool(llego[hay[k]])])
                if d >= inicio:
                    filas.append((int(d), int(hay[k]), float(cal(puntos[k]))))
            if d >= inicio:
                base.append((float(llego[hay].mean()), float(ok[hay].mean())))
        historial += del_mes
        print(f"Prueba {m}: {len(sel)} situaciones de entrenamiento", file=sys.stderr, flush=True)

    velas: dict[int, tuple] = {}

    def ganancia(i: int) -> float:
        p = int(rejilla.par[i])
        if p not in velas:
            velas[p] = P.leer_cache(carpeta / f"{rejilla.pares[p]}.npz")
        t, v = velas[p]
        d = int(rejilla.dia[i])
        a, b = np.searchsorted(t, [d, d + VENTANA])
        return operar(v[a:b].astype(np.float64), float(v[a - 1, 3])) * 100 - COMISION[rejilla.pares[p].split("/")[0]]

    def resumen(fs: list) -> dict:
        i = [f[1] for f in fs]
        return {"dias": len({f[0] for f in fs}), "monedas": len(fs),
                "llegaron": round(float(llego[i].mean()), 4) if fs else None,
                "acertaron": round(float(ok[i].mean()), 4) if fs else None,
                "ganancia": round(float(np.mean([ganancia(k) for k in i])), 2) if fs else None}

    media = np.mean(base, axis=0) if base else (np.nan, np.nan)
    return {"desde": desde, "dias": len(base), "umbral": CONFIANZA_MIN,
            "base": {"llegaron": round(float(media[0]), 4), "acertaron": round(float(media[1]), 4)},
            "top5": resumen(filas), "elegidas": resumen([f for f in filas if f[2] >= CONFIANZA_MIN])}, historial


# --- Comparación con la Predicción actual, en días reales ------------------------------------------------------

def _operacion(c: dict, prediccion: dict, carpeta: Path, clientes: dict, ahora: int) -> Optional[tuple[float, float]]:
    """(máximo a 10 días sobre el cierre de análisis, ganancia neta) entrando al precio publicado, en %. Las velas de
    1m cubren desde la publicación hasta la siguiente vela de 2H. ``None`` si todavía no se puede saber."""
    from .binance import MARKETS, BinanceClient

    dia, entrada = _ms(prediccion["escaneo_utc"]), c.get("precio_scan")
    t, v = P.leer_cache(carpeta / c["mercado"] / f"{c['simbolo']}.npz")
    completa = len(t) and int(t[-1]) + P.PASO_2H >= dia + VENTANA
    retirada = len(t) and ahora >= dia + VENTANA + 2 * P.DIA_MS  # dejó de cotizar: vale lo último que se vio
    if not entrada or not (completa or retirada):
        return None
    publicada = _ms(prediccion["calculada"]) // P.MINUTO_MS * P.MINUTO_MS
    siguiente = (publicada // P.PASO_2H + 1) * P.PASO_2H
    if c["mercado"] not in clientes:
        clientes[c["mercado"]] = BinanceClient(MARKETS[c["mercado"]])
    minutos = clientes[c["mercado"]].klines(c["simbolo"], "1m", 120, start_time=publicada, end_time=siguiente - 1)
    a, b, fin = np.searchsorted(t, [dia, siguiente, dia + VENTANA])
    if fin <= b:
        return None
    v = v.astype(np.float64)
    camino = np.vstack([np.array([[float(k[i]) for i in (1, 2, 3, 4)] for k in minutos]).reshape(-1, 4), v[b:fin, :4]])
    maximo = (float(v[a:fin, 1].max()) / float(c["close"]) - 1) * 100
    return maximo, operar(camino, float(entrada)) * 100 - COMISION[c["mercado"]]


def comparar(actuales: dict[str, dict], nuevas: dict[str, dict], carpeta: Path, anterior: Optional[dict] = None,
             ahora: Optional[int] = None) -> dict:
    """Día a día, las 5 primeras de la actual, las 5 primeras de la nueva y las elegidas de la nueva. Solo entran los
    días en que las dos se calcularon en vivo y ya pasaron los 10 días."""
    from .binance import BinanceError

    ahora = ahora or _ahora()
    dias = {d["fecha"]: d for d in (anterior or {}).get("dias", [])}
    clientes: dict = {}
    for fecha in sorted(set(actuales) & set(nuevas) - set(dias)):
        act, nue = actuales[fecha], nuevas[fecha]
        if P.reconstruida(act) or P.reconstruida(nue) or ahora < _ms(nue["escaneo_utc"]) + VENTANA:
            continue
        grupos = {"actual": (act, act["monedas"][:PRIMERAS]), "nueva_top5": (nue, nue["monedas"][:PRIMERAS]),
                  "nueva_elegidas": (nue, [c for c in nue["monedas"] if c.get("elegida")])}
        fila = {"fecha": fecha}
        try:
            for g, (p, monedas) in grupos.items():
                rs = [_operacion(c, p, carpeta, clientes, ahora) for c in monedas]
                if any(r is None for r in rs):
                    raise LookupError
                fila[g] = {"monedas": len(rs), "llegaron": sum(r[0] >= P.OBJETIVO for r in rs),
                           "ganancia": round(sum(r[1] for r in rs), 2)}
        except (BinanceError, LookupError):
            continue  # se vuelve a intentar la próxima vez
        fila["base"] = (act.get("base") or {}).get("llegaron")
        dias[fecha] = fila
    filas = [dias[f] for f in sorted(dias)]
    return {"dias": filas, "resumen": _resumen_comparacion(filas)}


def _resumen_comparacion(filas: list[dict], repeticiones: int = 5000) -> dict:
    """Acierto y ganancia por operación de cada grupo y diferencia con la actual, con IC 95 % remuestreando bloques de
    10 días seguidos (los resultados de días vecinos se solapan)."""
    n = len(filas)
    out: dict = {"dias": n}
    if not n:
        return out
    bases = [f["base"] for f in filas if f.get("base") is not None]
    out["base_llegaron"] = round(float(np.mean(bases)), 4) if bases else None
    azar = np.random.default_rng(0).integers(0, n, (repeticiones, -(-n // 10)))
    idx = ((azar[..., None] + np.arange(10)) % n).reshape(repeticiones, -1)[:, :n]
    grupos = ("actual", "nueva_top5", "nueva_elegidas")
    a = {g: np.array([[f[g]["monedas"], f[g]["llegaron"], f[g]["ganancia"]] for f in filas], float) for g in grupos}
    with np.errstate(invalid="ignore", divide="ignore"):
        medias = {g: (x[:, 1:].sum(axis=0) / x[:, 0].sum()) for g, x in a.items()}
        sorteo = {g: x[idx][..., 1:].sum(axis=1) / x[idx][..., :1].sum(axis=1) for g, x in a.items()}
    num = lambda v, d: round(float(v), d) if np.isfinite(v) else None
    for g in grupos:
        out[g] = {"dias_con_monedas": int((a[g][:, 0] > 0).sum()), "monedas": int(a[g][:, 0].sum()),
                  "llegaron": num(medias[g][0], 4), "ganancia": num(medias[g][1], 2)}
        if g != "actual" and n >= 20:  # con menos de dos bloques el intervalo no dice nada
            for k, nombre, dec in ((0, "llegaron", 4), (1, "ganancia", 2)):
                dif = sorteo[g][:, k] - sorteo["actual"][:, k]
                out[g][f"dif_{nombre}"] = [num(medias[g][k] - medias["actual"][k], dec),
                                          *(num(v, dec) for v in np.nanpercentile(dif, [2.5, 97.5]))]
    return out


# --- Línea de comandos ---------------------------------------------------------------------------------------

def _guardadas(carpeta: Path, version: int) -> dict[str, dict]:
    out = {}
    for ruta in sorted(carpeta.glob("*.json")):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ruta.stem):
            p = P._leer_json(ruta)
            if p and p.get("version") == version:
                out[ruta.stem] = p
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scanner_pump.prediccion_lgbm", description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=Path("datos/prediccion_lgbm"))
    parser.add_argument("--actual", type=Path, default=Path("datos/prediccion"), help="la Predicción actual (solo se lee)")
    parser.add_argument("--cache", type=Path, default=Path("cache/velas-2h"), help="velas de 2H (no van al repositorio)")
    parser.add_argument("--fecha", nargs="*", default=[],
                        help="velas de análisis a predecir (AAAA-MM-DD, hora Lima; por defecto la última y las que falten)")
    parser.add_argument("--probar", action="store_true", help="repetir la prueba hacia atrás (prueba.json e historial.json)")
    parser.add_argument("--sin-actualizar", action="store_true", help="no pedir nada a Binance (100 %% sin red)")
    parser.add_argument("--sin-actualizar-cache", action="store_true",
                        help="reutilizar la caché de 2H ya actualizada, pero sí pedir los precios de 1m")
    args = parser.parse_args(argv)

    ahora = _ahora()
    avisos = [] if (args.sin_actualizar or args.sin_actualizar_cache) else P.actualizar_cache(args.cache, ahora)
    rejilla = P.construir_rejilla(args.cache)
    x = np.hstack([rejilla.x, contexto(args.cache, rejilla.pares, rejilla.par, rejilla.dia)])
    print(f"Rejilla: {len(rejilla)} situaciones de {len(rejilla.pares)} pares desde 2023", file=sys.stderr)

    if args.probar:
        res, historial = probar(args.cache, rejilla, x)
        P._escribir_json(args.salida / "prueba.json", res)
        P._escribir_json(args.salida / "historial.json", historial)
        for k in ("top5", "elegidas"):
            if res[k]["monedas"]:
                print(f"Prueba desde {res['desde']}, {k}: {res[k]['monedas']} monedas en {res[k]['dias']} de {res['dias']} días; "
                      f"llegaron a +50 % el {res[k]['llegaron']:.1%} (media {res['base']['llegaron']:.1%}); "
                      f"{res[k]['ganancia']:+.2f} % por operación")

    historial = P._leer_json(args.salida / "historial.json") or []
    hechas = _guardadas(args.salida, VERSION)
    clientes: dict = {}
    for fecha, pred in hechas.items():  # primero lo que ya se sabe de las anteriores: sirve para calibrar
        cambio = False if args.sin_actualizar else P.rellenar_precio_scan(pred, clientes)
        if P.completar(pred, args.cache) or cambio:
            P._escribir_json(args.salida / f"{fecha}.json", pred)

    ultimo = (ahora // P.DIA_MS) * P.DIA_MS
    dias = [P._dia_de(f) for f in args.fecha] if args.fecha else [
        d for d in range(ultimo - 5 * P.DIA_MS, ultimo + 1, P.DIA_MS) if P.etiqueta(d) not in hechas]
    for dia in dias:
        cal = calibrar(historial, list(hechas.values()), dia)
        pred = predecir(args.cache, dia, rejilla, x, cal)
        if not args.sin_actualizar:
            P.rellenar_precio_scan(pred, clientes)
        P.completar(pred, args.cache)
        P._escribir_json(args.salida / f"{pred['fecha']}.json", pred)
        hechas[pred["fecha"]] = pred
        elegidas = [c["simbolo"] for c in pred["monedas"] if c["elegida"]]
        print(f"Predicción LightGBM del {P._iso(dia)[:10]} (vela de análisis del {pred['fecha']}): {pred['evaluadas']} "
              f"monedas sin explotar; elegidas: {', '.join(elegidas) or 'ninguna'}")

    if not args.sin_actualizar:
        ruta = args.salida / "comparacion.json"
        comp = comparar(_guardadas(args.actual, P.VERSION), hechas, args.cache, P._leer_json(ruta), ahora)
        P._escribir_json(ruta, comp)
        r = comp["resumen"]
        print(f"Comparación con la actual: {r['dias']} días en vivo con resultado")
        for g in ("actual", "nueva_top5", "nueva_elegidas"):
            if r.get(g) and r[g]["monedas"]:
                print(f"  {g}: {r[g]['monedas']} monedas, llegaron a +50 % el {r[g]['llegaron']:.1%}, "
                      f"{r[g]['ganancia']:+.2f} % por operación")
    for aviso in avisos:
        print(f"Aviso: {aviso}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
