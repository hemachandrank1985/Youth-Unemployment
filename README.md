# Youth Jobs Warning

A monthly estimate of which European countries face a jump in youth unemployment over the next 12 months.

A **jump** means that the average unemployment rate of people under 25, over six months, rises by 2 percentage
points or more in a year. With data to October 2026, youth unemployment had already jumped in Romania, Slovakia,
Belgium, Finland and Slovenia. No country was at high risk of a new jump. Cyprus and Austria were at elevated risk.

Authors: Raul Villamarin Rodriguez and Hemachandran K, Woxsen University.
Prepared with the help of Claude, an AI system.

## What is here

| Path | Content |
|---|---|
| `docs/index.html` | The public page. It works on its own in any browser. |
| `data/latest.csv` | This month's risk for every country |
| `data/forecast_log.csv` | Each month's published forecast. Past rows are never changed. |
| `data/past_forecasts.csv` | Every back-test forecast and what happened |
| `data/test_results.json` | Full test results and model coefficients |
| `data/eurostat.csv.gz` | The Eurostat figures used |
| `PROTOCOL.md` | The method, written before any forecast was scored |
| `src/`, `tests/` | All the code, and checks on the real data |

## Run it

    pip install -r requirements.txt
    python src/yjw.py fetch
    python -m unittest discover tests
    python src/yjw.py build

`.github/workflows/monthly.yml` does this on the 5th of every month and updates the page.

## Test results

Forecasts for January 2006 to November 2025: 6,647 country-months, 29 countries, 1,361 followed by a jump.

| | Area under ROC curve | Average precision | Brier score |
|---|---|---|---|
| Published model (eight measures) | 0.706 | 0.420 | 0.148 |
| Youth unemployment and its trend only | 0.569 | 0.283 | 0.164 |
| Base rate | 0.313 | 0.157 | 0.172 |

Gain in area under the curve over the simple rule: 0.137, 95% interval 0.097 to 0.183 (draws of whole years).
The protocol required this interval to lie above zero before the larger model could be published.

| Level | Forecasts | Followed by a jump | Average forecast |
|---|---|---|---|
| High | 475 | 54% | 67% |
| Elevated | 1,137 | 32% | 35% |
| Low | 5,035 | 15% | 11% |

| Robustness check | Published model | Simple rule | 95% interval for the gain |
|---|---|---|---|
| Jump of 3 points | 0.686 | 0.543 | 0.086 to 0.207 |
| Rise of 15% of the starting rate | 0.740 | 0.613 | 0.080 to 0.182 |
| Without forecasts whose outcome includes the pandemic | 0.722 | 0.581 | 0.098 to 0.192 |
| Without Cyprus, Estonia, Luxembourg, Malta | 0.712 | 0.599 | 0.073 to 0.159 |
| Unemployment known two months later (added after the protocol) | 0.693 | 0.518 | 0.120 to 0.235 |

The last check was added because some countries' monthly figures are quarterly values repeated three times, which
could give the back-test up to two months of extra knowledge.

## Limits

- The skill is real but moderate. Forecasts in neighbouring months overlap, so cases are not independent.
- Sudden shocks are missed. For 2008 the average forecast was 15% and jumps followed in 77% of cases.
- The test uses today's revised data, not the figures available at the time.
- The model describes risk. It does not identify causes, and its coefficients should not be read as effects.
- Small samples make the rates of Cyprus, Estonia, Luxembourg and Malta noisy.

## Data terms

Source: Eurostat, tables `une_rt_m`, `ei_bsco_m` and `ei_bssi_m_r2`. Dates of access are in `data/source.json`.
Eurostat allows reuse, commercial or not, if the source is named. The data have been modified: averages, changes
and forecasts are our own calculations, and Eurostat is not responsible for them.

Code: MIT licence. Calculated data: CC BY 4.0. Please cite as:
Villamarin Rodriguez, R. and Hemachandran K (2026). Youth Jobs Warning. Woxsen University.
