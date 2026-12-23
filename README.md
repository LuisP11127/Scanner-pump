# Scanner-pump

Capta las velas diarias de Binance (**spot** y **futuros USDⓈ-M perpetuos**, pares en USDT) que subieron
**un 10 % o más**. Cada vela se mide de dos formas y entra en la lista si cumple cualquiera de ellas:

| Medida | Cálculo | Ejemplo |
|---|---|---|
| **Mín→Máx** | `(máximo − mínimo) / mínimo` | mínimo 1.00, máximo 1.25 → **+25 %** |
| **Apertura→Cierre** | `(cierre − apertura) / apertura` | apertura 1.00, cierre 1.12 → **+12 %** |

Toda vela con Apertura→Cierre ≥ 10 % tiene también Mín→Máx ≥ 10 % (el mínimo nunca está por encima de la
apertura ni el máximo por debajo del cierre), así que la lista son las velas con Mín→Máx ≥ 10 % y de cada una
se indica si además cumple Apertura→Cierre (etiqueta **≥10%**).

Datos (API pública, sin claves):

- **Spot**: `https://data-api.binance.vision` (si falla, `api.binance.com`).
- **Futuros**: `https://www.binance.com` (si rechaza la conexión, `fapi.binance.com`).

## Fechas: velas de 00:00 UTC en hora Lima

Binance abre cada vela diaria a las **00:00 UTC**, que en Lima (UTC-5) son las **19:00 del día anterior**, y la
muestra con la fecha de Lima. Por eso la vela «del 2 de octubre» empieza el 2 oct a las 19:00 y **termina de
construirse el 3 oct a las 19:00** (hora Lima). Todas las fechas del scanner siguen ese criterio.

Ejemplo: el **3 de octubre a las 00:17** (hora Lima) todavía se está construyendo la vela del 2 de octubre, así
que el scanner toma **la última vela completa: la del 1 de octubre**. Si esa vela subió un 10 % o más, su
**fecha de análisis** es la vela anterior, **30 de septiembre**: el día que conviene estudiar para ver qué
anunciaba la explosión.

## La web: Escáner, Monedas listadas 2026, Seguimiento, Predicción y Predicción 1D

`python -m scanner_pump.web site` genera la página 🚀 (la publica sola el workflow **Web**). Tiene cinco
pestañas: **Escáner**, **Monedas listadas 2026**, **Seguimiento**, **Predicción** y **Predicción 1D**. Las peticiones a Binance salen desde tu
navegador, así que no hace falta ningún servidor.

**Gráficos con todo el historial.** Cada gráfico pide a Binance el máximo de velas por petición (1000) y, al
abrir el visor, sigue descargando hacia atrás, página a página y sin mover lo que estás viendo, hasta el listado
de la moneda (con un tope de 60 000 velas por gráfico). Debajo de la leyenda se ve cuántas hay: «Historial
completo: 40 161 velas de 2H desde el 16 ago 2017». El botón ⛶ (o la tecla `0`) muestra el historial entero.

### Escáner

- **Escanear** busca en spot y futuros la última vela diaria completa (o la fecha que elijas en **Vela 1D**).
  Con **Guardar en seguimiento** marcado, el resultado se guarda también en la pestaña Seguimiento.
- Al abrir la página se muestran las monedas del último día guardado en el seguimiento (el escaneo automático
  de cada día), sin tener que escanear.
- Filtros: **Todos / Spot / Futuros / No repetidas** (cada moneda una vez; si está en los dos mercados, la de
  spot), **Medida** (Mín→Máx o Apertura→Cierre), **Subida mín.** (≥ 10, 15, 20, 25, 30, 40, 50, 75 o 100 %),
  orden por mayor subida, volumen o símbolo, y búsqueda.
- Cada tarjeta trae su gráfico con **MA(7)**, **MA(25)** y **MA(99)** (colores de Binance), la vela de la
  explosión marcada en naranja y la de análisis en azul. **Gráfico 2H · 4H · 8H · 12H · 1D** cambia la
  temporalidad y **Tamaño S / M / L** agranda o achica las tarjetas.
- Al pulsar una tarjeta se abre el gráfico a pantalla completa:
  - **Siguiente** (o `→`) pasa a la siguiente criptomoneda, `←` a la anterior y `Esc` cierra;
  - `−` / `+` (o la rueda del ratón / pellizco) aleja y acerca, ⛶ (o `0`) muestra todo el historial y ◎ (o
    `E`) vuelve a la explosión;
  - **Hasta el análisis** (o `H`) oculta las velas posteriores: el gráfico tal como estaba al cerrar la fecha de
    análisis, para estudiarlo sin ver lo que pasó después;
  - las barras de volumen llevan encima sus medias **MA(5)** y **MA(25)**, como en Binance y Momento-A;
  - al pasar el ratón se ven apertura, máximo, mínimo, cierre, las dos subidas, las tres medias y el volumen de
    esa vela con sus dos medias.
- **Cargar informe** abre un `.html` o `.json` generado por la línea de comandos o por el workflow.

### Monedas listadas 2026

Todas las monedas que Binance listó en 2026, en spot y en futuros (pares en USDT), hayan subido o no,
**agrupadas por mes de listado** (el mes más reciente primero, o de enero en adelante). De cada una: la fecha y
hora de listado (hora Lima), el precio inicial, el precio actual, la variación desde el listado y sus
explosiones en el seguimiento (cuántas y la última). Cada mes resume cuántas hay en spot y en futuros, la
variación media y la mejor. Filtros **Todos / Spot / Futuros / No repetidas**, búsqueda y orden dentro del mes
(fecha de listado, mayor subida o moneda). Al pulsar una moneda se abre su gráfico con todo el historial desde
el listado, marcado con «Listado».

- **Fecha de listado:** en futuros, la de lanzamiento del contrato (`onboardDate` de Binance); en spot, la
  primera vela del par. Las que ya no cotizan siguen en la lista, marcadas con **No cotiza**.
- **Precio inicial:** la apertura de la primera vela de 1 minuto.
- Las fechas no cambian, así que el escaneo diario las guarda en `datos/listados.json` (solo pide a Binance los
  pares nuevos) y la web las lee de ahí. Lo que todavía no esté en el archivo lo pide tu navegador una sola vez
  y lo guarda.

### Seguimiento

Un apartado por día con explosiones (**Vela del 1 de octubre**, **Vela del 30 de septiembre**…), con las
columnas **Fecha de explosión** y **Fecha de análisis** (la vela anterior), las dos subidas, el cierre de la
vela, el **mínimo y el máximo después del escaneo**, el precio actual y la variación desde el cierre (se
actualiza cada minuto).

**Mínimo y máximo después del escaneo:** el precio más bajo y el más alto que alcanzó la moneda desde el
escaneo, en cualquier orden, cada uno con su % respecto al cierre de la vela y la hora (UTC) a la que llegó.
Cuentan desde el **cierre de la vela de la explosión** (00:00 UTC = 19:00 hora Lima), que es cuando corre el
escaneo automático, así que el punto de partida es el mismo para los escaneos automáticos y los manuales. Se
calculan en tu navegador con las velas de Binance (de 5 minutos los primeros días; más grandes según pasa el
tiempo, para cubrirlo todo en una petición), se guardan en el navegador y en cada visita solo se piden las
velas nuevas. El orden **Mayor máximo después del escaneo** pone arriba las que más subieron. Tiene los mismos filtros que
el escáner y al pulsar una moneda se abre su gráfico con las dos velas marcadas.

Los días llegan de dos sitios:

1. **El escaneo automático diario** (GitHub Actions) los guarda en el repositorio.
2. **Tus escaneos desde la web** se guardan en el navegador. Para guardarlos también en el repositorio (y
   verlos igual en el móvil y en el ordenador), pulsa **Guardar también en GitHub** y pega una clave
   (*fine-grained token*) creada en <https://github.com/settings/personal-access-tokens/new> con
   **Repository access → Only select repositories →** este repositorio y **Permissions → Contents → Read and
   write**. La clave se guarda solo en ese navegador y solo se envía a GitHub.

Cada día es un archivo `datos/seguimiento/AAAA-MM-DD.json`; si el workflow y la web guardan el mismo día, se
unen (cada moneda una vez por mercado). **Borrar** quita un día.

Entre el 6 y el 7 de octubre de 2026 el escáner exigió que el mínimo de la vela fuera antes que el máximo. Si
queda alguna moneda guardada con esa medida, su Mín→Máx sale con un asterisco y el día muestra **Volver a
escanear**, que la sustituye por la medida del día completo.

### Predicción

Predice la **explosión**: al cierre de la vela de análisis (el día antes), las monedas que **todavía no explotaron**
pero que mañana harán su vela de explosión (+10 %) y desde ese momento subirán **+50 %**. Cada día, al cierre de la
vela (19:00 hora Lima), se revisan **todas** las monedas de Binance cuya vela del día subió menos de 10 % de mínimo
a máximo (las que se movieron menos de 5 % en el último mes, casi estables, no cuentan) y quedan las 30 cuya huella
más se parece a la que tenían, el día antes de explotar, las monedas que lo hicieron.

Es un **historial**, una predicción por día, con la fecha de su vela de análisis (como la muestra Binance en hora
Lima): la «Predicción del 07-11-2026» usa la vela del 7 de noviembre, que va del 7 a las 19:00 al 8 a las 19:00, y
se calcula en cuanto esa vela cierra; la del 08-11-2026 al día siguiente, y así. No puede usar una vela más nueva:
la siguiente aún no ha cerrado. Se ven las 10 primeras (con un botón para ver las 30) y, de cada una, lo que pasó
después:

- **Día siguiente:** la vela siguiente de mínimo a máximo; ✓ si explotó (+10 % o más).
- **Desde el escaneo:** variación de 1 día desde el precio al publicarse el escaneo (`calculada`, vela de 1m; en
  reconstruidas, el cierre de la vela de análisis) hasta el cierre de la vela siguiente (00:00 UTC / 19:00 hora Lima).
  Se muestra en vivo durante ese día y queda congelada al cierre.
- **Máx después / Máx en 10 días:** el precio más alto desde el cierre de la vela de análisis (cuando empieza la
  explosión), en vivo mientras corren los 10 días; ✓ si **acertó**: explotó al día siguiente y llegó a +50 %.
- **Tasa de acierto** (arriba): de las 5 primeras de cada día, cuántas **acertaron** (explotaron al día siguiente
  y desde ahí subieron +50 % en 10 días), frente a la media de todas las monedas sin explotar de esos días; y, por
  separado, cuántas explotaron y cuántas llegaron a +50 %. Las **predicciones del día** (calculadas al cierre de la
  vela) se cuentan aparte de las **reconstruidas** (calculadas después, pero solo con lo que se sabía cada día); la
  que vale es la primera.

Cómo se calcula (`python -m scanner_pump.prediccion`, workflow **Predicción**; se guarda en
`datos/prediccion/AAAA-MM-DD.json` con la fecha de la vela de análisis):

- **La huella** de una moneda son sus velas de 2H, 4H, 8H y 12H hasta el cierre, 84 de cada una (7, 14, 28 y 42
  días): la forma del precio, cómo se reparte el volumen, la volatilidad, la tendencia y los **fractales** de 5
  velas (techos y suelos: cuántos hay, si van subiendo, la distancia al último y si ya rompió el último techo).
  Solo cuentan los fractales confirmados antes del cierre.
- **La biblioteca:** todas las monedas que hoy tiene Binance, cada 2 días desde 2023 (unas 400 000 situaciones),
  con lo que pasó después: **acertó** si la vela siguiente fue una explosión (+10 % de mínimo a máximo) y el máximo
  de los **10 días siguientes** subió **+50 %** sobre el cierre de la vela de análisis (cuando empieza la explosión).
- **Parecidas que acertaron:** de las 100 situaciones pasadas más parecidas (cuyo resultado ya se conocía ese
  día), qué parte acertó. Cuentan también las que no: una huella frecuente entre las que acertaron pero también
  entre las que no, no puntúa alto. Al lado salen tres parecidas que acertaron, con su vela de análisis.
- **¿Acierta?** En la prueba hacia atrás (mes a mes desde 2025, sin mirar el futuro, unas 180 000 velas de
  monedas que aún no habían explotado), de las 5 primeras de cada día **acertaron** (explotaron al día siguiente y
  subieron +50 %) el 7,7 %, frente a una media del 1,3 %: unas 6 veces más que al azar. Por separado, explotaron
  al día siguiente el 48 % (media 18 %) y llegaron a +50 % el 11,4 % (media 3,8 %). No es una garantía: la mayoría
  de las monedas de la lista no acierta.

### Predicción 1D

Apartado separado optimizado para **operaciones de 1 día** (`python -m scanner_pump.prediccion_1d`; se guarda en
`datos/prediccion_1d/AAAA-MM-DD.json`), sin alterar la pestaña **Predicción** (k-NN a 10 días):

- **Modelo (LightGBM 1D):** re-entrenado walk-forward sin mirar el futuro sobre la misma caché de velas de 2H. Combina
  las 108 variables de la huella multitemporal con 26 variables adicionales (vela diaria de análisis, volumen absoluto
  en USDT, aceleración/compresión de volumen y volatilidad, fuerza relativa frente a BTC, régimen de BTC, distancia a
  máximos/mínimos de 30 días, antigüedad del par y mercado) para estimar qué monedas tienen más probabilidad de
  **cerrar +10 % o más al día siguiente**.
- **Deduplicación normalizada:** agrupa contratos equivalentes (`DODOX`/`DODO`, `1000PEPE`/`PEPE`) para no ocupar dos
  puestos en el Top 5 ni duplicar eventos en entrenamiento.
- **Explicabilidad («Se parece a»):** un índice k-NN auxiliar sobre las 108 variables de la huella muestra 3 casos
  históricos parecidos que cerraron ≥ +10 % en 1 día.
- **Columnas de seguimiento 1D:** **Máx día sig.** (pico intradía de ese día) y **Desde el escaneo** (retorno real de
  1 día desde `calculada` hasta el cierre `00:00 UTC`, en vivo durante el día y congelada al cierre; ✓ si cerró ≥ +10 %).
  Arriba muestra el rendimiento acumulado del Top 5 (aciertos, media 1D y cartera compuesta neta de $1,000).

### Predicción de 10 días con LightGBM (en prueba, no sale en la web)

Un modelo candidato a sustituir al de **Predicción**, que corre aparte para compararlos con días reales
(`python -m scanner_pump.prediccion_lgbm --sin-actualizar-cache`; se guarda en `datos/prediccion_lgbm/`). No modifica
`datos/prediccion/`: solo lo lee.

- **Busca lo mismo** que la Predicción: explotar al día siguiente y subir +50 % en 10 días, entre las monedas que aún
  no explotaron.
- **Modelo:** media de 3 LightGBM con las 108 variables de la huella y 34 de contexto (de la moneda: rango, retornos,
  explosiones previas, volumen, antigüedad y distancia a máximos; del mercado: BTC, cuántas monedas suben, cuántas
  explotan y cuántas llegaron a +50 % en los últimos días). Se entrena cada día con lo que ya tiene resultado.
- **Confianza:** la puntuación se convierte en probabilidad de llegar a +50 % (`prob`) con el resultado de las
  elegidas anteriores. De las 5 primeras solo se eligen (`elegida`) las que llegan al 10 %: hay días con menos de 5.
- **Prueba hacia atrás** (`--probar`, `prueba.json`; mes a mes desde 2025, 355 días, sin mirar el futuro): las 5 primeras
  llegaron a +50 % el 15,4 % y las elegidas el 17,8 % (1 341 monedas en 307 días), frente al 11,7 % del k-NN actual en
  los mismos días y al 3,8 % de media. La ganancia por operación fue de +1,1 % en las elegidas y −1,3 % en el actual;
  no demuestra que se gane dinero. Usa solo las monedas de la caché, casi todas las que Binance tiene hoy. Los
  resultados de esta prueba (`historial.json`) sirven también para calcular la confianza de cada día.
- **Comparación** (`comparacion.json`): cada día en que las dos se calcularon en vivo y ya pasaron los 10 días, las 5
  primeras de cada una: cuántas llegaron a +50 % y la ganancia por operación, entrando al precio publicado, con venta
  en +50 %, stop en −20 % y cierre a los 10 días (con comisiones de 0,1 % en futuros y 0,2 % en spot).

## GitHub Actions

| Workflow | Cuándo | Qué hace |
|---|---|---|
| **Escaneo diario** (`escaneo-diario.yml`) | Cada día a las 00:07 UTC (19:07 hora Lima), justo después del cierre de la vela. También a mano. | Escanea la última vela completa y guarda las explosiones en `datos/seguimiento/`. Actualiza las fechas de listado en `datos/listados.json` (solo los pares nuevos). Deja el informe con los gráficos en **Artifacts → scanner-pump** y la tabla en el resumen. |
| **Predicción** (`prediccion.yml`) | Cada día a las 00:25 UTC, lanzado por el Worker de Cloudflare `reloj-scanner-pump` (ver abajo), y tras cada escaneo diario. También a mano (se pueden elegir velas de análisis o repetir la prueba). | Pone al día las velas de 2H de todos los pares (en la caché de Actions, no en el repositorio; la primera vez descarga desde 2022, hasta unos 35 minutos), calcula **Predicción** (`datos/prediccion/`), **Predicción 1D** (`datos/prediccion_1d/`, reutilizando la caché de 2H) y la de 10 días con LightGBM en prueba (`datos/prediccion_lgbm/`), y completa los resultados ya conocidos de días anteriores. |
| **Web** (`web.yml`) | Tras cada escaneo diario, cada predicción y cada cambio en `main`. | Publica la web en GitHub Pages con todo el seguimiento (`seguimiento.json`), las fechas de listado (`listados.json`), las predicciones (`prediccion/`) y las predicciones 1D (`prediccion_1d/`). |
| **Tests** (`tests.yml`) | En cada pull request y cambio en `main`. | Pasa los tests y comprueba la huella de la librería de gráficos. |

**Reloj de Cloudflare.** GitHub retrasa horas los workflows programados (el de las 00:25 UTC llegaba a correr entre
las 06:45 y las 08:10 UTC), pero los lanzados a mano arrancan en segundos. El Worker `reloj-scanner-pump`
([`cloudflare/reloj.js`](cloudflare/reloj.js)) tiene un Cron Trigger a las **00:25 UTC (19:25 hora Lima)** que lanza
**Predicción** con `workflow_dispatch`. Necesita el secreto `GITHUB_TOKEN` en el Worker (Cloudflare → Workers →
reloj-scanner-pump → Settings → Variables and Secrets): una clave fine-grained de GitHub con acceso a este
repositorio y el permiso **Actions: Read and write**. Su página (`https://reloj-scanner-pump.<subdominio>.workers.dev`)
dice si la clave está puesta. El horario de GitHub se queda como respaldo: si corre después, solo completa resultados.

**Escaneo manual:** **Actions → Escaneo diario → Run workflow**. Puedes dejar la fecha vacía (última vela
completa) o escribir una o varias fechas separadas por espacios (`2026-10-01 2026-10-02`, fecha de la vela en
hora Lima) para rellenar o volver a escanear días pasados, elegir el mercado y si se guarda en el seguimiento.

### Puesta en marcha

1. Une esta rama a `main` (los workflows programados solo se ejecutan desde la rama principal).
2. **Settings → Pages → Build and deployment → Source: GitHub Actions** (GitHub Pages es gratis en
   repositorios públicos; en privados hace falta GitHub Pro).
3. **Actions → Escaneo diario → Run workflow** para el primer escaneo. Al terminar, el workflow **Web** publica
   la página en `https://<tu-usuario>.github.io/Scanner-pump/`.

Desde entonces se actualiza sola cada día a las 19:07 (hora Lima); GitHub puede retrasar los workflows
programados unos minutos.

### Futuros desde los servidores de GitHub

Binance bloquea muchas conexiones desde servidores en la nube. Para spot, `data-api.binance.vision` responde
desde GitHub Actions. Para futuros se usa `www.binance.com` y, si falla, `fapi.binance.com`; si Binance
rechaza los dos, el workflow guarda igualmente spot, avisa en el resumen («Escaneo incompleto») y puedes
completar los futuros de ese día escaneando desde la web (con la clave de GitHub conectada se suman al mismo
archivo).

## Línea de comandos

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
python -m scanner_pump                          # spot + futuros, última vela completa
python -m scanner_pump --fecha 2026-09-28       # otra vela (fecha en hora Lima)
python -m scanner_pump -m futures --min-pct 20  # solo futuros, subidas de 20 % o más
python -m scanner_pump --min-volumen 1000000 --orden cuerpo --top 20
python -m scanner_pump --seguimiento datos/seguimiento   # guarda el día en el seguimiento
python -m scanner_pump --csv velas.csv --json velas.json
python -m scanner_pump.listados datos/listados.json      # actualiza las fechas de listado
```

Al terminar abre en el navegador el informe con los gráficos (`reportes/scanner-pump_<fecha>.html`).

| Opción | Por defecto | Descripción |
|---|---|---|
| `-m, --mercado {spot,futures,ambos}` | `ambos` | Mercado a escanear. |
| `-f, --fecha AAAA-MM-DD` | última vela completa | Vela a analizar, con la fecha con que Binance la muestra en hora Lima. |
| `--min-pct N` | `10` | Subida mínima en %. |
| `--min-volumen N` | `0` | Volumen mínimo de la vela, en USDT. |
| `-o, --orden {rango,cuerpo,volumen,simbolo}` | `rango` | Orden de la tabla. |
| `--top N` | — | Solo las N primeras de cada mercado. |
| `--seguimiento CARPETA` | — | Guarda las explosiones en `CARPETA/AAAA-MM-DD.json`. |
| `--csv / --json / --html ARCHIVO` | — | Exporta los resultados (el JSON y el HTML incluyen las velas de los gráficos). |
| `--sin-grafico`, `--no-abrir` | no | No generar el informe / no abrirlo. |
| `--incluir-stables`, `--incluir-acciones` | no | No descartar stablecoins ni acciones tokenizadas (bStocks). |
| `--workers N` | `8` | Descargas en paralelo. |
| `--spot-url / --futures-url` | ver arriba | URL base alternativa de la API. |

## Qué pares se analizan

- **Spot**: pares en USDT con estado `TRADING`, sin stablecoins/fiat como base y sin las acciones
  tokenizadas de Binance (bStocks: AAPLB, NVDAB…).
- **Futuros**: contratos USDⓈ-M **perpetuos** en USDT, sin índices ni activos no cripto (oro, acciones…).
- Los pares que no tenían vela ese día (aún no cotizaban) no cuentan como analizados.

El scanner respeta el límite de peso por minuto de Binance y reintenta ante errores `429` o de red.

## Tests

```bash
pip install pytest
python -m pytest
```

No es una recomendación de inversión.
