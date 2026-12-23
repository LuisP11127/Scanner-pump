import json

import numpy as np
import pytest

from scanner_pump import binance
from scanner_pump import prediccion as P
from scanner_pump import prediccion_lgbm as L

DIA = P.DIA_MS
T0 = P.DESDE_REJILLA


def _serie(dias, subidas=(), semilla=0, desde=T0):
    """Velas de 2H con ruido; en ``subidas`` la vela diaria sube +30 % y las dos siguientes otro tanto."""
    rng = np.random.default_rng(semilla)
    t = desde + np.arange(dias * 12, dtype=np.int64) * P.PASO_2H
    paso = rng.normal(0, 0.004, len(t))
    for d in subidas:
        paso[d * 12:(d + 3) * 12] += np.log(1.3) / 12
        paso[(d + 5) * 12:(d + 10) * 12] -= 3 * np.log(1.3) / 60
    precio = np.exp(np.cumsum(paso))
    o = np.r_[1.0, precio[:-1]]
    return t, np.column_stack([o, np.maximum(o, precio) * 1.002, np.minimum(o, precio) * 0.998, precio,
                               rng.uniform(1000, 2000, len(t))])


def _cache(tmp_path, dias=150):
    cache = tmp_path / "cache"
    pares = [("spot", "BTCUSDT", ()), ("futures", "AUSDT", (60, 90, 120)), ("spot", "AUSDT", (60, 90, 120)),
             ("futures", "1000PEPEUSDT", (70, 110)), ("spot", "PEPEUSDT", (70, 110)), ("futures", "BUSDT", (66, 100)),
             ("spot", "CUSDT", ()), ("futures", "DUSDT", (80,))]
    for i, (mercado, simbolo, subidas) in enumerate(pares):
        t, v = _serie(dias, subidas, i)
        (cache / mercado).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / mercado / f"{simbolo}.npz", t=t, ohlcv=v.astype(np.float32))
    return cache


def _recortar(cache, destino, hasta):
    for ruta in cache.glob("*/*.npz"):
        t, v = P.leer_cache(ruta)
        k = t < hasta
        (destino / ruta.parent.name).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destino / ruta.parent.name / ruta.name, t=t[k], ohlcv=v[k])
    return destino


@pytest.fixture
def ligero(monkeypatch):
    monkeypatch.setattr(L, "ARBOLES", 10)
    monkeypatch.setattr(L.entrenar, "__defaults__", (10,))


def test_contexto_no_mira_el_futuro(tmp_path):
    cache, dia = _cache(tmp_path), T0 + 100 * DIA
    pares = sorted(f"{r.parent.name}/{r.stem}" for r in cache.glob("*/*.npz"))
    par, dias = np.arange(len(pares)), np.full(len(pares), dia)
    entero = L.contexto(cache, pares, par, dias)
    hasta_hoy = L.contexto(_recortar(cache, tmp_path / "corta", dia), pares, par, dias)
    np.testing.assert_allclose(entero, hasta_hoy, rtol=1e-5, equal_nan=True)
    assert entero.shape == (len(pares), len(L.CONTEXTO))


def test_contexto_valores(tmp_path):
    cache, dia = _cache(tmp_path), T0 + 95 * DIA
    pares = ["futures/AUSDT", "spot/BTCUSDT", "spot/CUSDT"]
    x = L.contexto(cache, pares, np.array([0, 2]), np.array([dia, dia]))
    c = dict(zip(L.CONTEXTO, x.T))
    t, v = P.leer_cache(cache / "futures/AUSDT.npz")
    i = np.searchsorted(t, dia)
    assert c["c_ret7"][0] == pytest.approx(v[i - 1, 3] / v[i - 1 - 84, 3] - 1, rel=1e-4)
    assert c["c_rng1"][0] == pytest.approx((v[i - 12:i, 1].max() / v[i - 12:i, 2].min() - 1) * 100, rel=1e-4)
    assert c["c_exp30"][0] >= 3 and c["c_exp30"][1] == 0  # A explotó los días 90-92; C nunca
    assert list(c["c_es_futuros"]) == [1, 0] and list(c["c_tiene_futuros"]) == [1, 0]
    assert c["c_edad"][0] == 94 and c["dia_semana"][0] == c["dia_semana"][1]


def test_calibracion_sube_con_la_puntuacion_y_necesita_datos():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=2000)
    cal = L.Calibracion(s, rng.uniform(size=2000) < s * 0.3)
    p = cal(np.linspace(0, 1, 50))
    assert (np.diff(p) >= 0).all() and p[5] < 0.1 < p[-5]
    assert np.isnan(L.Calibracion(s[:50], s[:50] > 0.5)(0.9))


def test_calibrar_usa_solo_lo_ya_resuelto():
    historial = [[T0 + d * DIA, 0.1, d % 2 == 0] for d in range(100)]
    pred = {"escaneo_utc": P._iso(T0 + 120 * DIA),
            "monedas": [{"puntuacion": 0.2, "max_despues": 80.0}, {"puntuacion": 0.1, "max_despues": None}]}
    solapada = {**pred, "escaneo_utc": P._iso(T0 + 50 * DIA)}  # ese día ya está en el historial
    assert L.calibrar(historial, [pred, solapada], T0 + 60 * DIA).n == 50
    assert L.calibrar(historial, [pred, solapada], T0 + 130 * DIA).n == 100
    assert L.calibrar(historial, [pred, solapada], T0 + 131 * DIA).n == 101


def test_operar():
    v = lambda *f: np.array(f, float)
    assert L.operar(v([1, 1.1, 0.9, 1], [1, 1.6, 0.95, 1.4]), 1) == pytest.approx(0.5)
    assert L.operar(v([1, 1.6, 0.7, 1]), 1) == pytest.approx(-0.2)  # caben las dos: cuenta la pérdida
    assert L.operar(v([1, 1.1, 0.9, 1], [0.6, 0.7, 0.5, 0.6]), 1) == pytest.approx(-0.4)  # abre por debajo del stop
    assert L.operar(v([1, 1.2, 0.9, 1.1]), 1) == pytest.approx(0.1)


def test_predecir_no_repite_moneda_ni_mira_el_futuro(tmp_path, ligero):
    cache, dia = _cache(tmp_path), T0 + 130 * DIA

    def pred(carpeta):
        rejilla = P.construir_rejilla(carpeta)
        x = np.hstack([rejilla.x, L.contexto(carpeta, rejilla.pares, rejilla.par, rejilla.dia)])
        return L.predecir(carpeta, dia, rejilla, x, L.Calibracion([], []), ahora=dia + 60_000)

    a, b = pred(cache), pred(_recortar(cache, tmp_path / "corta", dia))
    assert a["umbral"] is None and a["evaluadas"] == len(a["monedas"]) > 0
    bases = [L.base_normalizada(c["simbolo"]) for c in a["monedas"]]
    assert len(set(bases)) == len(bases)
    assert [(c["simbolo"], c["puntuacion"]) for c in a["monedas"]] == [(c["simbolo"], c["puntuacion"]) for c in b["monedas"]]
    assert all(c["elegida"] == (i < 5) for i, c in enumerate(a["monedas"]))


def test_umbral_puede_dejar_el_dia_sin_monedas(tmp_path, ligero):
    cache, dia = _cache(tmp_path), T0 + 130 * DIA
    rejilla = P.construir_rejilla(cache)
    x = np.hstack([rejilla.x, L.contexto(cache, rejilla.pares, rejilla.par, rejilla.dia)])
    nunca = L.Calibracion(np.linspace(0, 1, 400), np.zeros(400, bool))
    p = L.predecir(cache, dia, rejilla, x, nunca, ahora=dia)
    assert p["umbral"] == L.CONFIANZA_MIN and p["monedas"] and not any(c["elegida"] for c in p["monedas"])


def _prediccion(simbolos, dia, **extra):
    return {"escaneo_utc": P._iso(dia), "calculada": P._iso(dia + 26 * 60_000), "base": {"llegaron": 0.04},
            "monedas": [{"mercado": "futures", "simbolo": s, "close": 1.0, "precio_scan": 1.0, **extra} for s in simbolos]}


def test_comparar(tmp_path, monkeypatch):
    dia = T0 + 60 * DIA
    for simbolo, fin in (("AUSDT", 1.6), ("BUSDT", 0.7)):
        t, v = _serie(80)
        v[:, :4] = 1.0
        v[t >= dia + 2 * DIA, :4] = fin
        (tmp_path / "futures").mkdir(exist_ok=True)
        np.savez_compressed(tmp_path / "futures" / f"{simbolo}.npz", t=t, ohlcv=v.astype(np.float32))
    monkeypatch.setattr(binance.BinanceClient, "klines", lambda self, *a, **k: [[0, "1", "1", "1", "1", "0"]])
    act, nue = {"d": _prediccion(["BUSDT"], dia)}, {"d": _prediccion(["AUSDT", "BUSDT"], dia)}
    nue["d"]["monedas"][0]["elegida"] = True
    assert L.comparar(act, nue, tmp_path, ahora=dia + 9 * DIA)["dias"] == []
    r = L.comparar(act, nue, tmp_path, ahora=dia + 11 * DIA)
    fila = r["dias"][0]
    assert fila["actual"] == {"monedas": 1, "llegaron": 0, "ganancia": pytest.approx(-30.1, abs=0.01)}
    assert fila["nueva_elegidas"] == {"monedas": 1, "llegaron": 1, "ganancia": pytest.approx(59.9, abs=0.01)}
    assert r["resumen"]["nueva_top5"]["llegaron"] == 0.5 and "dif_llegaron" not in r["resumen"]["nueva_top5"]
    monkeypatch.setattr(binance.BinanceClient, "klines", None)  # lo ya medido no se vuelve a pedir
    assert L.comparar(act, nue, tmp_path, r, ahora=dia + 12 * DIA) == r


def test_linea_de_comandos_no_toca_la_actual(tmp_path, ligero, monkeypatch):
    cache, dia = _cache(tmp_path), T0 + 130 * DIA
    monkeypatch.setattr(L, "_ahora", lambda: dia + 3_600_000)
    actual, salida = tmp_path / "actual", tmp_path / "nueva"
    P._escribir_json(actual / "2023-05-01.json", {"version": P.VERSION, "monedas": []})
    antes = {r.name: r.read_bytes() for r in actual.iterdir()}
    args = ["--cache", str(cache), "--salida", str(salida), "--actual", str(actual), "--sin-actualizar"]
    assert L.main([*args, "--fecha", P.etiqueta(dia)]) == 0
    guardada = json.loads((salida / f"{P.etiqueta(dia)}.json").read_text())
    assert guardada["modelo"] == "lightgbm-10d" and guardada["monedas"][0]["manana"] is not None
    assert {r.name: r.read_bytes() for r in actual.iterdir()} == antes
