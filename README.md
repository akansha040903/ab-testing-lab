# 🧪 A/B Testing & Experimentation Lab

**Should we ship it?** A Streamlit app that checks an experiment end to end and turns the statistics into a clear recommendation, demonstrated on a real 90,189-player mobile-game test.

**[▶ Open the live app](https://akansha040903-ab-testing-lab-app-zammlv.streamlit.app/)**

![App screenshot](docs/analyze.png)

## The case: Cookie Cats
Cookie Cats is a mobile puzzle game. Players hit a "gate" that forces them to wait or pay before continuing. The team randomly placed the first gate at **level 30** (control) or **level 40** (variant) to see whether a later gate keeps more players coming back.

## Results at a glance
| Metric | Gate at 30 | Gate at 40 | Change | 95% CI | p-value |
|---|---|---|---|---|---|
| 1-day retention | 44.82% | 44.23% | −0.59 pts | −1.24 to +0.06 | 0.074 |
| **7-day retention** | **19.02%** | **18.20%** | **−0.82 pts** | **−1.33 to −0.31** | **0.0016** |

- **Recommendation: keep the gate at level 30.** Moving it to level 40 lowered 7-day retention by 0.82 points (4.3% relative). The Bayesian view agrees: only a 0.1% chance that level 40 is better.
- **The split passes, but only just:** 49.56% / 50.44% (sample-ratio test p = 0.009). It clears the usual p < 0.001 alarm, but in a real team I'd check how players were assigned.
- **Multiple metrics:** with a Bonferroni correction for 2 metrics (alpha = 0.025), the 7-day result still holds; the 1-day result does not.
- **Rounds played is heavily skewed**, so the app compares medians with a Mann-Whitney test and bootstrap intervals instead of means.

## What the app does
| Tab | What it answers |
|---|---|
| **Analyze a test** | Upload any CSV (or use Cookie Cats): sample-ratio check, two-proportion z-test with confidence interval, Bayesian probability that B wins, practical-significance threshold, all metrics side by side, skewed-metric tests, and a plain-English **ship / don't ship** call |
| **Plan a test** | Power analysis: users needed per group and test length for a given baseline and minimum detectable effect |
| **CUPED** | Variance reduction with pre-experiment data. On a simulated test it removes **77% of the variance and halves the confidence interval**, the same precision as roughly 4x the users |
| **How it works** | The method behind each check |

![CUPED tab](docs/cuped.png)

## Methods
- Sample ratio mismatch: chi-square goodness-of-fit
- Two-proportion z-test (pooled SE for the test, unpooled SE for the interval)
- Bayesian A/B test with Beta(1,1) priors and expected loss
- Percentile bootstrap and Mann-Whitney U for skewed metrics
- Sample size, minimum detectable effect and achieved power (normal approximation)
- CUPED (Deng et al., 2013)
- 8 unit tests, including a check against `statsmodels`

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest tests
```
The app downloads the public Cookie Cats dataset on first run (or place `cookie_cats.csv` in `data/`).

## Files
| File | What it does |
|---|---|
| `abtest.py` | All the statistics, as small tested functions |
| `app.py` | The Streamlit app |
| `tests/test_abtest.py` | Unit tests |

Data: Cookie Cats mobile-game A/B test (public dataset, originally from Tactile Entertainment via DataCamp and Kaggle).
Built by Akansha Rakshe, MS Business Analytics & AI, UT Dallas.
