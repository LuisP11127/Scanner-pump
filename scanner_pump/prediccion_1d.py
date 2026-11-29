"""Predicción 1D: ranking diario de monedas que aún no explotaron con LightGBM optimizado para subidas de 1 día.

A diferencia de ``scanner_pump.prediccion`` (k-NN a 10 días con meta de +50 %), este módulo entrena un modelo
LightGBM walk-forward (sin mirar el futuro) cuyo objetivo es detectar monedas que **al día siguiente cierren con
una subida real de +10 % o más** (``cierre_dia_sig / cierre_analisis - 1 >= 10 %``).

Usa la misma caché de velas de 2H que ``prediccion.py`` (sin descargas adicionales de mercado), combinando:

- las 108 variables de la huella multitemporal (2H, 4H, 8H y 12H: forma, volumen, volatilidad, tendencia y fractales);
- 26 variables adicionales de contexto: vela diaria de análisis (rango, cuerpo, posición de cierre, mechas, volumen en
  USDT), aceleración/compresión de volumen y volatilidad, fuerza relativa frente a BTC, régimen de BTC, distancia a
  máximos/mínimos de 30 días, antigüedad del par y mercado (spot/futuros).

El orden de la tabla lo decide LightGBM (puntuación continua, sin empates y con deduplicación normalizada de tickers
como ``DODOX``/``DODO`` o ``1000PEPE``/``PEPE``). Un índice k-NN auxiliar sobre la huella (108 variables) aporta las 3
situaciones históricas parecidas que cerraron ≥ +10 % en 1 día («Se parece a»).
"""

from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

import lightgbm as lgb
import numpy as np

from . import prediccion as P

VERSION = 1
OBJETIVO_1D = 10.0  # % de cierre al día siguiente sobre el cierre de la vela de análisis
COMISION = {"spot": 0.002, "futures": 0.001}  # ida y vuelta estándar de Binance (taker)

MULT_RE = re.compile(r"^(1000000|100000|10000|1000|1M)(?=[A-Z])")
ALIAS_BASE = {
    "DODOX": "DODO",
    "MBABYDOGE": "BABYDOGE",
    "NEIROCTO": "NEIRO",
}

EXTRA_NOMBRES = [
    "pct_rango", "pct_cuerpo", "close_pos", "upper_wick", "lower_wick", "log_vol_usdt",
    "vol_r_6h_7d", "vol_r_24h_7d", "vol_r_24h_30d", "volat_r_1d_14d", "range_r_7d_30d",
    "ret_1d_self", "ret_3d_self", "ret_7d_self", "ret_14d_self",
    "rel_btc_1d", "rel_btc_3d", "rel_btc_7d", "rel_btc_14d",
    "btc_ret_1d", "btc_ret_7d", "btc_vol_7d",
    "dist_max_30d", "dist_min_30d", "log_edad_dias", "es_futuros",
]


def nombres_1d() -> list[str]:
    """Nombre de las 134 variables del modelo 1D (108 de la huella + 26 de contexto)."""
    return P.nombres() + EXTRA_NOMBRES


def base_normalizada(simbolo: str) -> str:
    """Moneda subyacente normalizada para no duplicar contratos equivalentes (1000PEPE → PEPE, DODOX → DODO)."""
    base = simbolo[:-4] if simbolo.endswith("USDT") else simbolo
    base = MULT_RE.sub("", base)
    return ALIAS_BASE.get(base, base)


def _btc_referencia(carpeta: Path) -> tuple[np.ndarray, np.ndarray]:
    """Velas de 2H de BTCUSDT para calcular fuerza relativa y régimen del mercado (vacío si no está en caché)."""
    for mercado in ("spot", "futures"):
        ruta = carpeta / mercado / "BTCUSDT.npz"
        if ruta.exists():
            t, v = P.leer_cache(ruta)
            if len(t):
                return t, v.astype(np.float64)
    return np.zeros(0, np.int64), np.zeros((0, 5), np.float64)


def _btc_en(btc_t: np.ndarray, btc_v: np.ndarray, dia: int) -> tuple[float, float, float, float, float]:
    """Retornos logarítmicos de BTC (1d, 3d, 7d, 14d) y volatilidad 7d cerrados antes de ``dia``."""
    if not len(btc_t):
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    i = int(np.searchsorted(btc_t, dia))
    if i < 168:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    c_now = float(btc_v[i - 1, 3])
    if c_now <= 0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

    def ret(dias: int) -> float:
        j = int(np.searchsorted(btc_t, dia - dias * P.DIA_MS))
        if j <= 0:
            return 0.0
        c0 = float(btc_v[j - 1, 3])
        return float(np.log(c_now / c0)) if c0 > 0 else 0.0

    w7 = btc_v[max(0, i - 84):i]
    vol7 = float(np.mean(np.log(np.maximum(w7[:, 1], 1e-12) / np.maximum(w7[:, 2], 1e-12))))
    return (ret(1), ret(3), ret(7), ret(14), vol7)


def _extra_en(t: np.ndarray, v: np.ndarray, dia: int, es_futuros: bool,
              btc: tuple[np.ndarray, np.ndarray]) -> Optional[tuple[dict, np.ndarray]]:
    """Vela de análisis (si no explotó y se mueve) y sus 26 variables adicionales cerradas antes de ``dia``."""
    i = int(np.searchsorted(t, dia))
    if i == 0 or int(t[i - 1]) != dia - P.PASO_2H:
        return None
    i_hoy = int(np.searchsorted(t, dia - P.DIA_MS))
    hoy = v[i_hoy:i]
    if len(hoy) < 6:
        return None
    o, c, hi, lo = float(hoy[0, 0]), float(hoy[-1, 3]), float(hoy[:, 1].max()), float(hoy[:, 2].min())
    if min(o, c, lo) <= 0:
        return None
    pct_rango = (hi / lo - 1.0) * 100.0
    if pct_rango >= P.QUIETA:
        return None
    i_30 = int(np.searchsorted(t, dia - 30 * P.DIA_MS))
    mes = v[i_30:i]
    if not len(mes):
        return None
    min30, max30 = float(mes[:, 2].min()), float(mes[:, 1].max())
    if min30 <= 0 or (max30 / min30 - 1.0) * 100.0 < P.MOVIMIENTO_MIN:
        return None

    pct_cuerpo = (c / o - 1.0) * 100.0
    close_pos = (c - lo) / max(hi - lo, 1e-12)
    upper_wick = (hi - max(o, c)) / c
    lower_wick = (min(o, c) - lo) / c
    vol_usdt = float((hoy[:, 4] * hoy[:, 3]).sum())
    log_vol_usdt = float(np.log1p(max(vol_usdt, 0.0)))

    qv = mes[:, 4] * mes[:, 3]
    qv_6h = float(qv[-3:].mean()) if len(qv) >= 3 else float(qv.mean())
    qv_24h = float(qv[-12:].mean()) if len(qv) >= 12 else float(qv.mean())
    qv_7d = float(qv[-84:].mean()) if len(qv) >= 84 else float(qv.mean())
    qv_30d = float(qv.mean())
    vol_r_6h_7d = float(np.log((qv_6h + 1.0) / (qv_7d + 1.0)))
    vol_r_24h_7d = float(np.log((qv_24h + 1.0) / (qv_7d + 1.0)))
    vol_r_24h_30d = float(np.log((qv_24h + 1.0) / (qv_30d + 1.0)))

    hl_1d = float(np.mean(np.log(np.maximum(hoy[:, 1], 1e-12) / np.maximum(hoy[:, 2], 1e-12))))
    w14 = v[max(0, i - 168):i]
    hl_14d = float(np.mean(np.log(np.maximum(w14[:, 1], 1e-12) / np.maximum(w14[:, 2], 1e-12))))
    volat_r_1d_14d = hl_1d / max(hl_14d, 1e-6)

    w7 = v[max(0, i - 84):i]
    rng_7d = float(np.log(max(float(w7[:, 1].max()), 1e-12) / max(float(w7[:, 2].min()), 1e-12)))
    rng_30d = float(np.log(max30 / min30))
    range_r_7d_30d = rng_7d / max(rng_30d, 1e-6)

    def ret_propio(dias: int) -> float:
        j = int(np.searchsorted(t, dia - dias * P.DIA_MS))
        if j <= 0:
            return 0.0
        c0 = float(v[j - 1, 3])
        return float(np.log(c / c0)) if c0 > 0 else 0.0

    r1, r3, r7, r14 = ret_propio(1), ret_propio(3), ret_propio(7), ret_propio(14)
    b1, b3, b7, b14, bvol7 = _btc_en(btc[0], btc[1], dia)
    dist_max_30d = float(np.log(c / max30))
    dist_min_30d = float(np.log(c / min30))
    log_edad = float(np.log1p(max(0.0, (dia - int(t[0])) / P.DIA_MS)))

    xe = np.array([
        pct_rango, pct_cuerpo, close_pos, upper_wick, lower_wick, log_vol_usdt,
        vol_r_6h_7d, vol_r_24h_7d, vol_r_24h_30d, volat_r_1d_14d, range_r_7d_30d,
        r1, r3, r7, r14,
        r1 - b1, r3 - b3, r7 - b7, r14 - b14,
        b1, b7, bvol7,
        dist_max_30d, dist_min_30d, log_edad, 1.0 if es_futuros else 0.0,
    ], dtype=np.float32)
    if not np.isfinite(xe).all():
        return None

    fila = {
        "apertura": dia - P.DIA_MS, "open": o, "high": hi, "low": lo, "close": c,
        "volumen": round(vol_usdt, 2), "pct_rango": round(pct_rango, 2), "pct_cuerpo": round(pct_cuerpo, 2),
        "manana": None, "max_1d": None, "ret_1d": None,
    }
    ultimo = int(t[-1]) + P.PASO_2H
    if ultimo >= dia + P.DIA_MS:
        m = v[i:int(np.searchsorted(t, dia + P.DIA_MS))]
        if len(m) and float(m[:, 2].min()) > 0 and float(m[-1, 3]) > 0:
            fila["manana"] = round((float(m[:, 1].max()) / float(m[:, 2].min()) - 1.0) * 100.0, 2)
            fila["max_1d"] = round((float(m[:, 1].max()) / c - 1.0) * 100.0, 2)
            fila["ret_1d"] = round((float(m[-1, 3]) / c - 1.0) * 100.0, 2)
    return fila, xe


def _resultado_dia_siguiente(t: np.ndarray, v: np.ndarray, dia: int, close_ana: float) -> Optional[tuple[float, float, float, float]]:
    """Devuelve ``(manana_rango, max_1d, ret_1d, cierre_manana)`` si la vela diaria siguiente ya cerró."""
    if not len(t) or int(t[-1]) + P.PASO_2H < dia + P.DIA_MS or close_ana <= 0:
        return None
    m = v[int(np.searchsorted(t, dia)):int(np.searchsorted(t, dia + P.DIA_MS))]
    if not len(m):
        return None
    hi, lo, cl = float(m[:, 1].max()), float(m[:, 2].min()), float(m[-1, 3])
    if lo <= 0 or cl <= 0:
        return None
    return (
        round((hi / lo - 1.0) * 100.0, 2),
        round((hi / close_ana - 1.0) * 100.0, 2),
        round((cl / close_ana - 1.0) * 100.0, 2),
        cl,
    )


class Rejilla1D:
    """Todas las monedas que aún no habían explotado, cada 2 días desde 2023, con su resultado a 1 día."""

    def __init__(self, pares: list[str], par: np.ndarray, dia: np.ndarray, ret_1d: np.ndarray,
                 max_1d: np.ndarray, x_base: np.ndarray, x: np.ndarray) -> None:
        self.pares, self.par, self.dia = pares, par, dia
        self.ret_1d, self.max_1d, self.x_base, self.x = ret_1d, max_1d, x_base, x
        self._dedup = self._deduplicar()

    def __len__(self) -> int:
        return len(self.dia)

    def _deduplicar(self) -> np.ndarray:
        """Una fila por moneda subyacente y día (prefiriendo futuros sobre spot si existe en ambos)."""
        bases = [base_normalizada(p.split("/")[1]) for p in self.pares]
        es_fut = [p.startswith("futures/") for p in self.pares]
        mask = np.zeros(len(self.dia), dtype=bool)
        vistos = set()
        for solo_fut in (True, False):
            for i in range(len(self.dia)):
                p = int(self.par[i])
                if es_fut[p] != solo_fut or not np.isfinite(self.ret_1d[i]):
                    continue
                clave = (bases[p], int(self.dia[i]))
                if clave not in vistos:
                    vistos.add(clave)
                    mask[i] = True
        return mask

    def entrenamiento(self, hasta: int) -> tuple[np.ndarray, np.ndarray]:
        """Situaciones deduplicadas cuyo cierre de 1 día ya se conocía en ``hasta`` (``dia + 1d <= hasta``)."""
        sel = np.flatnonzero(self._dedup & (self.dia + P.DIA_MS <= hasta))
        return self.x[sel], (self.ret_1d[sel] >= OBJETIVO_1D).astype(np.int32)

    def biblioteca_vecinas(self, hasta: int) -> P.Biblioteca:
        """Índice k-NN sobre las 108 variables de la huella para explicar «Se parece a» (solo ganadoras ≥ +10 % 1D)."""
        llego = self.ret_1d >= OBJETIVO_1D
        conocida = self._dedup & (self.dia + P.DIA_MS <= hasta)
        muestra = np.array([P._muestra(self.pares[p].split("/")[1], int(d)) for p, d in zip(self.par, self.dia)], bool)
        sel = np.flatnonzero(conocida & (llego | muestra))
        return P.Biblioteca(
            self.x_base[sel], llego[sel], np.where(llego[sel], 1.0, float(P.MUESTRA_NO)),
            [(self.pares[self.par[i]], int(self.dia[i]), float(self.ret_1d[i])) for i in sel],
        )


_BTC_WORKER: tuple[np.ndarray, np.ndarray] = (np.zeros(0, np.int64), np.zeros((0, 5), np.float64))


def _iniciar_worker(btc: tuple[np.ndarray, np.ndarray]) -> None:
    global _BTC_WORKER
    _BTC_WORKER = btc


def _rejilla_1d_de(ruta: Path) -> tuple[list, list, list]:
    t, v = P.leer_cache(ruta)
    v = v.astype(np.float64)
    if len(t) < 400:
        return [], [], []
    es_futuros = ruta.parent.name == "futures"
    grupos = P.agrupadas(t, v)
    inicio = max(P.DESDE_REJILLA, (int(t[0]) // P.DIA_MS) * P.DIA_MS + P.HISTORIA_MIN)
    inicio += (inicio - P.DESDE_REJILLA) % P.PASO_REJILLA
    filas, x_bases, xs = [], [], []
    for dia in range(inicio, int(t[-1]) + P.PASO_2H + 1, P.PASO_REJILLA):
        res = _extra_en(t, v, dia, es_futuros, _BTC_WORKER)
        if res is None:
            continue
        fila, xe = res
        xh = P.huella(t, v, dia, grupos)
        if xh is None:
            continue
        filas.append((
            dia,
            np.nan if fila["ret_1d"] is None else fila["ret_1d"],
            np.nan if fila["max_1d"] is None else fila["max_1d"],
        ))
        x_bases.append(xh)
        xs.append(np.concatenate([xh, xe]))
    return filas, x_bases, xs


def construir_rejilla_1d(carpeta: Path) -> Rejilla1D:
    rutas = sorted(carpeta.glob("*/*.npz"))
    btc = _btc_referencia(carpeta)
    pares, par, filas, x_bases, xs = [], [], [], [], []
    if len(rutas) <= 8:
        _iniciar_worker(btc)
        resultados = [_rejilla_1d_de(r) for r in rutas]
    else:
        with ProcessPoolExecutor(initializer=_iniciar_worker, initargs=(btc,)) as pool:
            resultados = list(pool.map(_rejilla_1d_de, rutas, chunksize=8))
    for ruta, (f, xb, x) in zip(rutas, resultados):
        if f:
            par += [len(pares)] * len(f)
            pares.append(f"{ruta.parent.name}/{ruta.stem}")
            filas += f
            x_bases += xb
            xs += x
    a = np.array(filas, dtype=np.float64).reshape(-1, 3)
    nb, nx = len(P.nombres()), len(nombres_1d())
    return Rejilla1D(
        pares, np.array(par, np.int32), a[:, 0].astype(np.int64), a[:, 1], a[:, 2],
        np.vstack(x_bases).astype(np.float32) if x_bases else np.zeros((0, nb), np.float32),
        np.vstack(xs).astype(np.float32) if xs else np.zeros((0, nx), np.float32),
    )


def entrenar_lgbm(x: np.ndarray, y: np.ndarray) -> Optional[lgb.LGBMClassifier]:
    """Entrena el clasificador LightGBM regularizado para subidas de 1 día (``None`` si faltan clases)."""
    pos = int(y.sum())
    neg = len(y) - pos
    if pos < 2 or neg < 2:
        return None
    model = lgb.LGBMClassifier(
        n_estimators=350,
        learning_rate=0.03,
        num_leaves=23,
        max_depth=5,
        min_child_samples=min(150, max(5, len(y) // 10)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=10.0,
        scale_pos_weight=min(10.0, neg / max(pos, 1)),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(x, y)
    return model


def candidatas_1d(carpeta: Path, dia: int,
                  btc: Optional[tuple[np.ndarray, np.ndarray]] = None) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Monedas cuya vela de análisis (cierre en ``dia``) aún no explotó, con sus 108 y 134 variables."""
    btc = btc if btc is not None else _btc_referencia(carpeta)
    monedas, x_bases, xs = [], [], []
    for ruta in sorted(carpeta.glob("*/*.npz")):
        t, v = P.leer_cache(ruta)
        if len(t) < 400 or int(t[0]) > dia - P.HISTORIA_MIN:
            continue
        v = v.astype(np.float64)
        es_futuros = ruta.parent.name == "futures"
        res = _extra_en(t, v, dia, es_futuros, btc)
        if res is None:
            continue
        fila, xe = res
        xh = P.huella(t, v, dia)
        if xh is None:
            continue
        simbolo = ruta.stem
        monedas.append({
            "mercado": ruta.parent.name, "simbolo": simbolo, "base": simbolo[:-4], "quote": simbolo[-4:],
            "fecha": P.etiqueta(dia), **fila,
        })
        x_bases.append(xh)
        xs.append(np.concatenate([xh, xe]))
    nb, nx = len(P.nombres()), len(nombres_1d())
    return (
        monedas,
        np.vstack(x_bases).astype(np.float32) if x_bases else np.zeros((0, nb), np.float32),
        np.vstack(xs).astype(np.float32) if xs else np.zeros((0, nx), np.float32),
    )


def predecir_1d(carpeta: Path, dia: int, rejilla: Rejilla1D, ahora: Optional[int] = None,
                modelo: Optional[lgb.LGBMClassifier] = None,
                biblio: Optional[P.Biblioteca] = None) -> dict:
    """Las ``TOP`` monedas que aún no explotaron ordenadas por LightGBM 1D, con 3 vecinas históricas explicativas."""
    x_tr, y_tr = rejilla.entrenamiento(dia)
    monedas, x_base, x = candidatas_1d(carpeta, dia)
    out = {
        "version": VERSION, "modelo": "lightgbm-1d", "fecha": P.etiqueta(dia), "escaneo_utc": P._iso(dia),
        "calculada": P._iso(ahora or int(datetime.now(timezone.utc).timestamp() * 1000)),
        "entrenamiento": {"situaciones": int(len(y_tr)), "subieron_10": int(y_tr.sum())},
        "evaluadas": 0, "monedas": [],
    }
    if not monedas or not len(y_tr):
        return out
    modelo = modelo or entrenar_lgbm(x_tr, y_tr)
    if modelo is None:
        return out
    senal = modelo.predict_proba(x)[:, 1]
    mejor = {}
    for i, c in enumerate(monedas):  # una sola entrada por moneda subyacente (deduplica spot/futuros y 1000X/DODOX)
        clave = base_normalizada(c["simbolo"])
        if clave not in mejor or senal[i] > senal[mejor[clave]]:
            mejor[clave] = i
    elegidas = sorted(mejor.values(), key=lambda i: -float(senal[i]))
    out["evaluadas"] = len(mejor)
    top_idx = elegidas[:P.TOP]
    biblio = biblio or rejilla.biblioteca_vecinas(dia)
    idx_vec = biblio.vecinas(x_base[top_idx]) if len(biblio) and top_idx else None
    for pos, i in enumerate(top_idx):
        c = monedas[i]
        c["senal"] = round(float(senal[i]), 4)
        if idx_vec is not None:
            ganadoras = [j for j in idx_vec[pos] if biblio.llego[j]][:3] or list(idx_vec[pos][:3])
            c["vecinas"] = [[*biblio.info[j][0].split("/")[::-1], biblio.info[j][1], round(biblio.info[j][2], 2)] for j in ganadoras]
        else:
            c["vecinas"] = []
        out["monedas"].append(c)
    return out


def completar_1d(prediccion: dict, carpeta: Path) -> bool:
    """Rellena lo ocurrido el día siguiente (``manana``, ``max_1d``, ``ret_1d`` y ``scan_1d``) y la media del día."""
    dia = int(datetime.fromisoformat(prediccion["escaneo_utc"].replace("Z", "+00:00")).timestamp() * 1000)
    es_recon = P.reconstruida(prediccion)
    cambio = False
    for c in prediccion.get("monedas", []):
        falta_res = any(c.get(k) is None for k in ("manana", "max_1d", "ret_1d"))
        falta_scan = c.get("scan_1d") is None
        if not falta_res and not falta_scan:
            continue
        t, v = P.leer_cache(carpeta / c["mercado"] / f"{c['simbolo']}.npz")
        if not len(t):
            continue
        res = _resultado_dia_siguiente(t, v.astype(np.float64), dia, float(c.get("close") or 0))
        if res is None:
            continue
        manana, max_1d, ret_1d, cierre = res
        for k, val in (("manana", manana), ("max_1d", max_1d), ("ret_1d", ret_1d)):
            if c.get(k) != val:
                c[k] = val
                cambio = True
        if falta_scan:
            base_scan = c.get("precio_scan") or (c.get("close") if es_recon else None)
            if base_scan:
                c["scan_1d"] = round((cierre / float(base_scan) - 1.0) * 100.0, 2)
                if c.get("precio_scan") is None:
                    c["precio_scan"] = base_scan
                cambio = True
    base = prediccion.get("base") or {}
    if base.get("acertaron") is None:
        nueva = media_del_dia_1d(carpeta, dia)
        if nueva and nueva != base:
            prediccion["base"] = nueva
            cambio = True
    return cambio


def media_del_dia_1d(carpeta: Path, dia: int) -> Optional[dict]:
    """De todas las monedas sin explotar ese día: cuántas cerraron ≥ +10 % al día siguiente y cuántas en verde."""
    sub10, verdes, rets, vistas = [], [], [], set()
    for ruta in sorted(carpeta.glob("*/*.npz"), key=lambda r: (r.parent.name != "futures", r.stem)):
        clave = base_normalizada(ruta.stem)
        if clave in vistas:
            continue
        t, v = P.leer_cache(ruta)
        if len(t) < 400 or int(t[0]) > dia - P.HISTORIA_MIN:
            continue
        vf = v.astype(np.float64)
        a = P.vela_analisis(t, vf, dia)
        if a is None or a["pct_rango"] >= P.QUIETA or not P.se_mueve(t, vf, dia):
            continue
        vistas.add(clave)
        res = _resultado_dia_siguiente(t, vf, dia, float(a["close"]))
        if res is not None:
            _, _, ret_1d, _ = res
            sub10.append(ret_1d >= OBJETIVO_1D)
            verdes.append(ret_1d > 0)
            rets.append(ret_1d)
    if not sub10:
        return None
    return {
        "monedas": len(sub10),
        "acertaron": round(float(np.mean(sub10)), 4),
        "verdes": round(float(np.mean(verdes)), 4),
        "media_1d": round(float(np.mean(rets)), 2),
    }


def _retorno_1d_de(c: dict) -> Optional[float]:
    v = c.get("scan_1d")
    return v if v is not None else c.get("ret_1d")


def resumen_dia_1d(prediccion: dict, n: int = 5) -> dict:
    """Resumen de las ``n`` primeras monedas de una predicción 1D: aciertos ≥ +10 %, verdes y retorno medio."""
    top = prediccion.get("monedas", [])[:n]
    medidas = [(c, _retorno_1d_de(c)) for c in top if _retorno_1d_de(c) is not None]
    if not medidas:
        return {"acertaron": 0, "verdes": 0, "de": 0, "media_1d": None, "media_1d_neto": None}
    rets = [r for _, r in medidas]
    netos = [((1.0 + r / 100.0) * (1.0 - COMISION.get(c.get("mercado", "spot"), 0.002)) - 1.0) * 100.0 for c, r in medidas]
    return {
        "acertaron": sum(r >= OBJETIVO_1D for r in rets),
        "verdes": sum(r > 0 for r in rets),
        "de": len(rets),
        "media_1d": round(float(np.mean(rets)), 2),
        "media_1d_neto": round(float(np.mean(netos)), 2),
    }


def en_vivo_1d(predicciones: list[dict]) -> dict:
    """Rendimiento acumulado de las 5 primeras de cada día (ordenadas cronológicamente para la cartera de $1,000)."""
    ordenadas = sorted(predicciones, key=lambda p: p.get("escaneo_utc") or p["fecha"])
    r = {
        "dias": 0, "acertaron": 0, "verdes": 0, "de": 0,
        "media_1d": None, "cap_1000_neto": None, "base_acertaron": None, "base_verdes": None,
    }
    rets_todos, base_acc, base_ver = [], [], []
    cap = 1000.0
    for p in ordenadas:
        s, base = resumen_dia_1d(p), p.get("base") or {}
        if not s["de"]:
            continue
        r["dias"] += 1
        r["acertaron"] += s["acertaron"]
        r["verdes"] += s["verdes"]
        r["de"] += s["de"]
        for c in p.get("monedas", [])[:5]:
            v = _retorno_1d_de(c)
            if v is not None:
                rets_todos.append(v)
        if s["media_1d_neto"] is not None:
            cap *= 1.0 + s["media_1d_neto"] / 100.0
        if base.get("acertaron") is not None:
            base_acc.append(base["acertaron"])
        if base.get("verdes") is not None:
            base_ver.append(base["verdes"])
    if r["dias"]:
        r["media_1d"] = round(float(np.mean(rets_todos)), 2)
        r["cap_1000_neto"] = round(cap, 2)
    if base_acc:
        r["base_acertaron"] = round(float(np.mean(base_acc)), 4)
    if base_ver:
        r["base_verdes"] = round(float(np.mean(base_ver)), 4)
    return r


def probar_1d(rejilla: Rejilla1D, desde: str = "2026-01-01") -> dict:
    """Prueba hacia atrás mes a mes sin mirar el futuro: LightGBM se entrena al inicio de cada mes solo con los días
    cuyo cierre de 1 día ya se conocía, y se evalúan las 5 primeras de cada día de la rejilla."""
    inicio = int(datetime.fromisoformat(desde).replace(tzinfo=timezone.utc).timestamp() * 1000)
    meses = sorted({datetime.fromtimestamp(d / 1000, timezone.utc).strftime("%Y-%m") for d in rejilla.dia if d >= inicio})
    conocida = np.isfinite(rejilla.ret_1d)
    bases = [base_normalizada(p.split("/")[1]) for p in rejilla.pares]
    comis = [COMISION.get(p.split("/")[0], 0.002) for p in rejilla.pares]

    top5_acc, top5_ver, top5_rets = [], [], []
    base_acc, base_ver, base_rets = [], [], []
    cap = peak = 1000.0
    max_dd = 0.0

    for mes in meses:
        a = int(datetime.fromisoformat(mes + "-01").replace(tzinfo=timezone.utc).timestamp() * 1000)
        b = int(datetime.fromisoformat((datetime.fromisoformat(mes + "-01") + timedelta(days=32)).strftime("%Y-%m-01"))
                .replace(tzinfo=timezone.utc).timestamp() * 1000)
        prueba = np.flatnonzero(conocida & (rejilla.dia >= a) & (rejilla.dia < b))
        x_tr, y_tr = rejilla.entrenamiento(a)
        if not len(prueba) or not len(y_tr):
            continue
        modelo = entrenar_lgbm(x_tr, y_tr)
        if modelo is None:
            continue
        score = modelo.predict_proba(rejilla.x[prueba])[:, 1]
        for dia in np.unique(rejilla.dia[prueba]):
            sel = np.flatnonzero(rejilla.dia[prueba] == dia)
            vistos, top = set(), []
            for j in sel[np.argsort(-score[sel], kind="stable")]:
                idx = int(prueba[j])
                bn = bases[int(rejilla.par[idx])]
                if bn not in vistos:
                    vistos.add(bn)
                    top.append(idx)
                if len(top) == 5:
                    break
            if not top:
                continue
            r_top = rejilla.ret_1d[top]
            r_net = np.mean([(1.0 + float(rejilla.ret_1d[idx]) / 100.0) * (1.0 - comis[int(rejilla.par[idx])]) - 1.0 for idx in top])
            cap *= 1.0 + float(r_net)
            peak = max(peak, cap)
            max_dd = min(max_dd, cap / peak - 1.0)
            top5_acc.append(float(np.mean(r_top >= OBJETIVO_1D)))
            top5_ver.append(float(np.mean(r_top > 0)))
            top5_rets.extend(r_top.tolist())

            filas = prueba[sel]
            r_all = rejilla.ret_1d[filas]
            base_acc.append(float(np.mean(r_all >= OBJETIVO_1D)))
            base_ver.append(float(np.mean(r_all > 0)))
            base_rets.append(float(np.mean(r_all)))

    r4 = lambda xs: round(float(np.mean(xs)), 4) if xs else None
    r2 = lambda xs: round(float(np.mean(xs)), 2) if xs else None
    return {
        "desde": desde, "dias": len(top5_acc), "situaciones": int(conocida[rejilla.dia >= inicio].sum()),
        "base": {"acertaron": r4(base_acc), "verdes": r4(base_ver), "media_1d": r2(base_rets)},
        "top5": {
            "acertaron": r4(top5_acc), "verdes": r4(top5_ver), "media_1d": r2(top5_rets),
            "cap_1000_neto": round(cap, 2) if top5_acc else None,
            "max_dd_neto": round(max_dd * 100.0, 2) if top5_acc else None,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scanner_pump.prediccion_1d", description=__doc__.splitlines()[0])
    parser.add_argument("--salida", type=Path, default=Path("datos/prediccion_1d"))
    parser.add_argument("--cache", type=Path, default=Path("cache/velas-2h"), help="velas de 2H (no van al repositorio)")
    parser.add_argument("--fecha", nargs="*", default=[],
                        help="velas de análisis a predecir (AAAA-MM-DD, hora Lima; por defecto la última y las que falten)")
    parser.add_argument("--probar", action="store_true", help="repetir la prueba hacia atrás (prueba.json)")
    parser.add_argument("--sin-actualizar", action="store_true", help="no pedir nada a Binance (100 % sin red)")
    parser.add_argument("--sin-actualizar-cache", action="store_true",
                        help="reutilizar la caché de 2H ya actualizada, pero sí pedir el precio de 1m del escaneo")
    args = parser.parse_args(argv)

    ahora = int(datetime.now(timezone.utc).timestamp() * 1000)
    avisos = [] if (args.sin_actualizar or args.sin_actualizar_cache) else P.actualizar_cache(args.cache, ahora)
    rejilla = construir_rejilla_1d(args.cache)
    print(f"Rejilla 1D: {len(rejilla)} situaciones de {len(rejilla.pares)} pares desde 2023", file=sys.stderr)

    hechas = {}
    for ruta in sorted(args.salida.glob("*.json")):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", ruta.stem):
            p = P._leer_json(ruta)
            if not p or p.get("version") != VERSION:
                ruta.unlink()
            else:
                hechas[ruta.stem] = p

    ultimo = (ahora // P.DIA_MS) * P.DIA_MS
    if args.fecha:
        dias = [P._dia_de(f) for f in args.fecha]
    else:
        dias = [d for d in range(ultimo - 5 * P.DIA_MS, ultimo + 1, P.DIA_MS) if P.etiqueta(d) not in hechas]

    clientes: dict = {}
    # Si se reconstruyen varios días seguidos, reutilizamos modelo y biblioteca por bloques de 7 días
    modelo_cache = None
    biblio_cache = None
    ultimo_entreno = None
    for dia in sorted(dias):
        if ultimo_entreno is None or dia - ultimo_entreno >= 7 * P.DIA_MS or len(dias) <= 2:
            x_tr, y_tr = rejilla.entrenamiento(dia)
            modelo_cache = entrenar_lgbm(x_tr, y_tr) if len(y_tr) else None
            biblio_cache = rejilla.biblioteca_vecinas(dia)
            ultimo_entreno = dia
        pred = predecir_1d(args.cache, dia, rejilla, ahora, modelo=modelo_cache, biblio=biblio_cache)
        if not args.sin_actualizar:
            P.rellenar_precio_scan(pred, clientes)
        completar_1d(pred, args.cache)
        P._escribir_json(args.salida / f"{pred['fecha']}.json", pred)
        hechas[pred["fecha"]] = pred
        print(f"Predicción 1D del {P._iso(dia)[:10]} (vela de análisis del {pred['fecha']}): {pred['evaluadas']} monedas "
              f"sin explotar; primeras: {', '.join(c['simbolo'] for c in pred['monedas'][:5])}")

    for fecha, pred in hechas.items():
        cambio = False if args.sin_actualizar else P.rellenar_precio_scan(pred, clientes)
        if completar_1d(pred, args.cache) or cambio:
            P._escribir_json(args.salida / f"{fecha}.json", pred)

    if args.probar:
        res = probar_1d(rejilla)
        P._escribir_json(args.salida / "prueba.json", res)
        print(f"Prueba 1D desde {res['desde']} ({res['dias']} días): Top 5 subieron +{OBJETIVO_1D:.0f} % el "
              f"{res['top5']['acertaron']:.1%} (media {res['base']['acertaron']:.1%}), media 1D "
              f"{res['top5']['media_1d']:+.2f} %, cartera $1,000 neta: ${res['top5']['cap_1000_neto']:,.2f}")

    for aviso in avisos:
        print(f"Aviso: {aviso}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
