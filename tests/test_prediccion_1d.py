import json

import numpy as np

from scanner_pump import prediccion as P
from scanner_pump import prediccion_1d as P1
from scanner_pump import web

DIA = P.DIA_MS
T0 = 1_700_006_400_000 - 1_700_006_400_000 % DIA  # medianoche UTC


def _serie(dias, subidas=(), semilla=0):
    """Velas de 2H casi planas; ``subidas``: días donde la vela diaria sube +25 % y cierra arriba."""
    rng = np.random.default_rng(semilla)
    t = T0 + np.arange(dias * 12, dtype=np.int64) * P.PASO_2H
    precio = 1.0 + 0.01 * np.cumsum(rng.normal(size=len(t)))
    precio = np.abs(precio) + 0.5
    for d in subidas:
        i = d * 12
        precio[i:i + 12] *= np.linspace(1.0, 1.25, 12)
        precio[i + 12:] *= 1.25
    o = np.r_[precio[0], precio[:-1]]
    v = np.column_stack([
        o,
        np.maximum(o, precio) * 1.003,
        np.minimum(o, precio) * 0.997,
        precio,
        rng.uniform(1000, 2000, len(t)),
    ])
    return t, v


def _cache(tmp_path):
    cache = tmp_path / "cache"
    pares = [
        ("spot", "BTCUSDT", ()),
        ("futures", "AUSDT", (60, 80, 100)),
        ("spot", "AUSDT", (60, 80, 100)),
        ("futures", "DODOXUSDT", (70, 90)),
        ("spot", "DODOUSDT", (70, 90)),
        ("futures", "BUSDT", (66, 86, 106)),
        ("spot", "CUSDT", (74, 94)),
        ("futures", "DUSDT", (119,)),  # explota en la vela de análisis del día 119 -> no es candidata
    ]
    for i, (mercado, simbolo, subidas) in enumerate(pares):
        t, v = _serie(140, subidas=subidas, semilla=i)
        (cache / mercado).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / mercado / f"{simbolo}.npz", t=t, ohlcv=v.astype(np.float32))
    return cache


def test_base_normalizada():
    assert P1.base_normalizada("1000PEPEUSDT") == "PEPE"
    assert P1.base_normalizada("PEPEUSDT") == "PEPE"
    assert P1.base_normalizada("DODOXUSDT") == "DODO"
    assert P1.base_normalizada("DODOUSDT") == "DODO"
    assert P1.base_normalizada("1MBABYDOGEUSDT") == "BABYDOGE"
    assert P1.base_normalizada("BTCUSDT") == "BTC"


def test_extra_sin_fuga_del_futuro():
    t, v = _serie(60, semilla=1)
    btc = _serie(60, semilla=2)
    dia = T0 + 50 * DIA
    _, xe1 = P1._extra_en(t, v, dia, True, btc)
    assert xe1.shape == (len(P1.EXTRA_NOMBRES),)
    # Alterar velas posteriores al cierre no cambia ninguna variable de entrada
    v2 = v.copy()
    v2[t >= dia, :4] *= 5.0
    btc2 = (btc[0], btc[1].copy())
    btc2[1][btc2[0] >= dia, :4] *= 5.0
    _, xe2 = P1._extra_en(t, v2, dia, True, btc2)
    assert np.array_equal(xe1, xe2)


def test_rejilla_predecir_y_completar_1d(tmp_path):
    cache = _cache(tmp_path)
    rejilla = P1.construir_rejilla_1d(cache)
    assert len(rejilla) > 0 and rejilla.x.shape[1] == len(P1.nombres_1d())
    # Deduplicación: la misma moneda base (A y DODO/DODOX) solo entra una vez por día en entrenamiento
    dia = T0 + 120 * DIA
    x_tr, y_tr = rejilla.entrenamiento(dia)
    assert len(x_tr) > 0 and y_tr.sum() >= 2
    assert (rejilla.dia[rejilla._dedup & (rejilla.dia + DIA <= dia)] + DIA <= dia).all()

    pred = P1.predecir_1d(cache, dia, rejilla, ahora=dia + 26 * P.MINUTO_MS)
    assert pred["version"] == P1.VERSION and pred["modelo"] == "lightgbm-1d" and not P.reconstruida(pred)
    simbolos = [c["simbolo"] for c in pred["monedas"]]
    bases = [P1.base_normalizada(s) for s in simbolos]
    assert "DUSDT" not in simbolos  # explotó ese día -> no candidata
    assert len(bases) == len(set(bases))  # sin duplicados A/A ni DODO/DODOX
    assert [c["senal"] for c in pred["monedas"]] == sorted((c["senal"] for c in pred["monedas"]), reverse=True)
    assert all(0.0 <= c["senal"] <= 1.0 and len(c["vecinas"]) > 0 for c in pred["monedas"])

    # En vivo sin precio_scan: completar rellena manana/max_1d/ret_1d pero NO inventa scan_1d
    assert P1.completar_1d(pred, cache)
    assert all(c["max_1d"] is not None and c["ret_1d"] is not None and c.get("scan_1d") is None for c in pred["monedas"])
    assert pred["base"]["acertaron"] is not None and pred["base"]["verdes"] is not None

    # Al poner precio_scan, completar congela scan_1d usando precio_scan
    for c in pred["monedas"]:
        c["precio_scan"] = c["close"] * 1.02
    assert P1.completar_1d(pred, cache)
    assert all(c["scan_1d"] is not None for c in pred["monedas"])
    assert not P1.completar_1d(pred, cache)

    # En reconstruida sin precio_scan: completar usa close de análisis
    recon = P1.predecir_1d(cache, dia, rejilla, ahora=dia + 5 * DIA)
    assert P.reconstruida(recon) and P1.completar_1d(recon, cache)
    assert all(c["precio_scan"] == c["close"] and c["scan_1d"] == c["ret_1d"] for c in recon["monedas"])


def test_resumen_en_vivo_1d_y_web(tmp_path):
    monedas = [
        {"mercado": "futures", "simbolo": "AUSDT", "scan_1d": 20.0},
        {"mercado": "spot", "simbolo": "BUSDT", "scan_1d": 10.0},
        {"mercado": "futures", "simbolo": "CUSDT", "scan_1d": -5.0},
        {"mercado": "spot", "simbolo": "DUSDT", "scan_1d": 0.0},
        {"mercado": "futures", "simbolo": "EUSDT", "scan_1d": 5.0},
        {"mercado": "spot", "simbolo": "FUSDT", "scan_1d": 99.0},  # puesto 6: no entra en Top 5
    ]
    pred = {
        "version": P1.VERSION, "fecha": "2026-11-25", "escaneo_utc": "2026-11-27T00:00:00Z",
        "calculada": "2026-11-27T00:26:00Z", "evaluadas": 400, "monedas": monedas,
        "base": {"monedas": 400, "acertaron": 0.02, "verdes": 0.45, "media_1d": -0.2},
    }
    res = P1.resumen_dia_1d(pred)
    assert res["acertaron"] == 2 and res["verdes"] == 3 and res["de"] == 5 and res["media_1d"] == 6.0
    vivo = P1.en_vivo_1d([pred])
    assert vivo["dias"] == 1 and vivo["acertaron"] == 2 and vivo["verdes"] == 3 and vivo["media_1d"] == 6.0
    assert vivo["cap_1000_neto"] is not None and 1055.0 < vivo["cap_1000_neto"] < 1060.0

    vieja = dict(pred, fecha="2026-11-05", escaneo_utc="2026-11-07T00:00:00Z", calculada="2026-11-20T00:00:00Z")
    salida = tmp_path / "datos_1d"
    salida.mkdir()
    (salida / "2026-11-25.json").write_text(json.dumps(pred), encoding="utf-8")
    (salida / "2026-11-05.json").write_text(json.dumps(vieja), encoding="utf-8")
    (salida / "2026-11-01.json").write_text(json.dumps({"version": 99, "fecha": "2026-11-01", "monedas": []}), encoding="utf-8")
    (salida / "prueba.json").write_text(json.dumps({"desde": "2026-01-01", "dias": 10}), encoding="utf-8")

    web.write_predictions_1d(salida, tmp_path / "site_1d", "2026-11-29T00:00:00Z")
    indice = json.loads((tmp_path / "site_1d" / "indice.json").read_text(encoding="utf-8"))
    assert [d["fecha"] for d in indice["dias"]] == ["2026-11-25", "2026-11-05"]
    assert indice["en_vivo"]["reales"]["dias"] == 1 and indice["en_vivo"]["reconstruidas"]["dias"] == 1
    assert indice["prueba"]["desde"] == "2026-01-01"
    assert not (tmp_path / "site_1d" / "2026-11-01.json").exists()


def test_probar_1d_sin_mirar_el_futuro(tmp_path):
    rejilla = P1.construir_rejilla_1d(_cache(tmp_path))
    res = P1.probar_1d(rejilla, desde="2024-01-01")
    assert res["dias"] > 0 and 0 <= res["top5"]["acertaron"] <= 1
    assert res["top5"]["cap_1000_neto"] is not None and res["top5"]["max_dd_neto"] <= 0
