"""A/B Testing & Experimentation Lab: Streamlit app.
Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import abtest as T

DATA_URL = ("https://raw.githubusercontent.com/ryanschaub/"
            "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv")

st.set_page_config(page_title="A/B Testing Lab", page_icon="🧪", layout="wide")
st.title("🧪 A/B Testing & Experimentation Lab")
st.caption("Check an experiment end to end: is the split healthy, is the change real, is it big enough "
           "to matter, and what should we do?")


@st.cache_data
def load_sample() -> pd.DataFrame:
    try:
        return pd.read_csv("data/cookie_cats.csv")
    except FileNotFoundError:
        return pd.read_csv(DATA_URL)


tab_analyze, tab_power, tab_cuped, tab_about = st.tabs(
    ["Analyze a test", "Plan a test (power)", "CUPED: faster tests", "How it works"])

# ---------------- Analyze ----------------
def analyze_tab():
    src = st.radio("Data", ["Cookie Cats mobile-game test (90,189 players)", "Upload my own CSV"],
                   horizontal=True)
    if src.startswith("Upload"):
        up = st.file_uploader("CSV with one row per user: a group column and a 0/1 metric column", type="csv")
        if up is None:
            st.info("Upload a file to continue.")
            return
        df = pd.read_csv(up)
    else:
        df = load_sample()
        st.markdown("Players were randomly given the first gate (a forced wait) at **level 30** "
                    "(control) or **level 40** (variant). Did moving it change how many players come back?")

    c1, c2, c3 = st.columns(3)
    group_col = c1.selectbox("Group column", df.columns,
                             index=list(df.columns).index("version") if "version" in df.columns else 0)
    groups = sorted(df[group_col].dropna().unique().tolist())
    if len(groups) != 2:
        st.error(f"The group column needs exactly 2 groups; found {len(groups)}.")
        return
    control = c2.selectbox("Control (A)", groups, index=0)
    variant = [g for g in groups if g != control][0]
    c2.caption(f"Variant (B): **{variant}**")
    binary_cols = [c for c in df.columns if df[c].dropna().isin([0, 1, True, False]).all() and c != group_col]
    if not binary_cols:
        st.error("No 0/1 metric column found.")
        return
    metric = c3.selectbox("Metric (0/1)", binary_cols,
                          index=binary_cols.index("retention_7") if "retention_7" in binary_cols else 0)

    with st.expander("Settings"):
        s1, s2, s3 = st.columns(3)
        alpha = s1.select_slider("Significance level (alpha)", [0.01, 0.05, 0.10], value=0.05)
        practical = s2.number_input("Smallest change that matters (percentage points)", 0.0, 10.0, 0.5, 0.1) / 100
        higher_better = s3.toggle("Higher is better", value=True)

    a = df[df[group_col] == control][metric].astype(int)
    b = df[df[group_col] == variant][metric].astype(int)
    srm = T.srm_check(len(a), len(b))
    res = T.two_prop_ztest(int(a.sum()), len(a), int(b.sum()), len(b), alpha)
    bayes = T.bayes_prob_b_better(int(a.sum()), len(a), int(b.sum()), len(b))
    dec = T.decide(srm, res, higher_better, practical, alpha)

    color = {"Ship B": "green", "Keep A (B is worse)": "red"}.get(dec["verdict"], "orange")
    st.markdown(f"### Recommendation: :{color}[{dec['verdict']}]")
    for r in dec["reasons"]:
        st.markdown(f"- {r}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{metric}: A ({control})", f"{res.rate_a:.2%}")
    m2.metric(f"{metric}: B ({variant})", f"{res.rate_b:.2%}", f"{res.abs_diff:+.2%} pts")
    m3.metric("p-value", f"{res.p_value:.4f}")
    m4.metric("Chance B is better (Bayesian)", f"{bayes['prob_b_better']:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("1. Is the split healthy?")
        st.write(f"A: {srm['n_a']:,} users ({srm['share_a']:.2%}) · B: {srm['n_b']:,} users "
                 f"({1 - srm['share_a']:.2%}) · sample-ratio test p = {srm['p_value']:.4f}")
        if srm["srm_detected"]:
            st.error("Sample ratio mismatch: the split is off by more than chance. Don't trust the results.")
        elif srm["p_value"] < 0.05:
            st.warning("Passes the usual SRM threshold (p < 0.001), but the split is slightly uneven. "
                       "Worth checking how users were assigned.")
        else:
            st.success("The split looks as designed.")
    with right:
        st.subheader("2. How big is the change?")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[res.abs_diff * 100], y=[metric], mode="markers",
                                 marker=dict(size=14, color=color),
                                 error_x=dict(type="data", symmetric=False,
                                              array=[(res.ci_high - res.abs_diff) * 100],
                                              arrayminus=[(res.abs_diff - res.ci_low) * 100])))
        fig.add_vline(x=0, line_dash="dash")
        if practical:
            for v in (practical * 100, -practical * 100):
                fig.add_vline(x=v, line_dash="dot", line_color="gray")
        fig.update_layout(height=220, xaxis_title="B minus A (percentage points, 95% CI)",
                          margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.subheader("3. All metrics at a glance")
    rows = []
    for m in binary_cols:
        aa = df[df[group_col] == control][m].astype(int)
        bb = df[df[group_col] == variant][m].astype(int)
        r = T.two_prop_ztest(int(aa.sum()), len(aa), int(bb.sum()), len(bb), alpha)
        rows.append({"metric": m, "A": f"{r.rate_a:.2%}", "B": f"{r.rate_b:.2%}",
                     "change (pts)": f"{r.abs_diff:+.2%}", "95% CI": f"{r.ci_low:+.2%} to {r.ci_high:+.2%}",
                     "p-value": round(r.p_value, 4)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if len(binary_cols) > 1:
        st.caption(f"Testing {len(binary_cols)} metrics: with a Bonferroni correction, "
                   f"use alpha = {alpha / len(binary_cols):.4f} per metric.")

    num_cols = [c for c in df.select_dtypes("number").columns if c not in binary_cols and df[c].nunique() > 2
                and c.lower() not in ("userid", "user_id", "id")]
    if num_cols:
        st.subheader("4. Skewed numeric metric")
        nm = st.selectbox("Numeric metric", num_cols)
        na, nb = df[df[group_col] == control][nm], df[df[group_col] == variant][nm]
        mw = T.mann_whitney(na, nb)
        boot = T.bootstrap_diff(na.values, nb.values, np.median, n_boot=1000)
        st.write(f"Median A = {na.median():,.1f}, median B = {nb.median():,.1f}. "
                 f"Mann-Whitney p = {mw['p_value']:.4f}. Bootstrap 95% CI for the median difference: "
                 f"{boot['ci_low']:+.1f} to {boot['ci_high']:+.1f}.")
        st.caption("Means are pulled around by a few heavy players, so medians and rank tests are safer here.")


with tab_analyze:
    analyze_tab()

# ---------------- Power ----------------
with tab_power:
    st.subheader("How many users do I need?")
    p1, p2, p3, p4 = st.columns(4)
    base = p1.number_input("Current conversion rate (%)", 0.1, 99.0, 19.0, 0.5) / 100
    mde = p2.number_input("Smallest change to detect (points)", 0.05, 20.0, 1.0, 0.05) / 100
    a_ = p3.select_slider("Alpha", [0.01, 0.05, 0.10], value=0.05, key="pa")
    pw = p4.select_slider("Power", [0.7, 0.8, 0.9, 0.95], value=0.8)
    n = T.sample_size_two_prop(base, mde, a_, pw)
    st.metric("Users needed per group", f"{n:,}", f"{2 * n:,} in total")
    daily = st.number_input("Users entering the test per day (both groups)", 100, 10_000_000, 5000, 100)
    st.write(f"At {daily:,} users a day, the test needs about **{int(np.ceil(2 * n / daily))} days**. "
             "Run it for at least one full week so weekday and weekend behavior are both included.")
    xs = np.linspace(mde / 4, mde * 3, 40)
    fig = go.Figure(go.Scatter(x=xs * 100, y=[T.sample_size_two_prop(base, x, a_, pw) for x in xs],
                               mode="lines"))
    fig.update_layout(height=300, xaxis_title="Smallest change to detect (points)",
                      yaxis_title="Users per group", yaxis_type="log",
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Halving the change you want to detect roughly quadruples the users you need.")

# ---------------- CUPED ----------------
with tab_cuped:
    st.subheader("CUPED: same test, tighter answer")
    st.markdown("CUPED uses each user's behavior **before** the test (here, last month's spend) to "
                "remove noise that has nothing to do with the change being tested. The estimate stays "
                "unbiased, but the confidence interval shrinks, so tests can finish sooner. "
                "Cookie Cats has no pre-test data, so this tab uses a **simulated** experiment.")
    k1, k2 = st.columns(2)
    n_sim = k1.slider("Users", 2000, 50000, 20000, 1000)
    eff = k2.slider("True effect ($ per user)", 0.0, 2.0, 0.5, 0.1)
    sim = T.simulate_experiment(n_sim, eff)
    g = sim["group"] == 1
    cu = T.cuped(sim["post"], sim["pre"])
    raw = T.welch_ttest(sim["post"][~g], sim["post"][g])
    adj = T.welch_ttest(cu["y_adj"][~g], cu["y_adj"][g])
    q1, q2, q3 = st.columns(3)
    q1.metric("Variance removed", f"{cu['variance_reduction']:.0%}")
    q2.metric("CI width without CUPED", f"±${(raw['ci_high'] - raw['diff']):.2f}")
    q3.metric("CI width with CUPED", f"±${(adj['ci_high'] - adj['diff']):.2f}")
    fig = go.Figure()
    for name, r in [("Without CUPED", raw), ("With CUPED", adj)]:
        fig.add_trace(go.Scatter(x=[r["diff"]], y=[name], mode="markers", marker=dict(size=14),
                                 error_x=dict(type="data", symmetric=False, array=[r["ci_high"] - r["diff"]],
                                              arrayminus=[r["diff"] - r["ci_low"]])))
    fig.add_vline(x=eff, line_dash="dot", annotation_text="true effect")
    fig.add_vline(x=0, line_dash="dash")
    fig.update_layout(height=250, showlegend=False, xaxis_title="Estimated effect ($ per user, 95% CI)",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.write(f"p-value without CUPED: {raw['p_value']:.4f} · with CUPED: {adj['p_value']:.2g}. "
             f"Reaching the same precision without CUPED would take about "
             f"{1 / (1 - cu['variance_reduction']):.1f}x as many users.")

# ---------------- About ----------------
with tab_about:
    st.markdown("""
**The checks, in order**
1. **Sample ratio mismatch (SRM):** a chi-square test on group sizes. If the split is off, randomization is broken and nothing else can be trusted.
2. **Two-proportion z-test:** is the difference in conversion rates bigger than chance? Reported with a 95% confidence interval, not just a p-value.
3. **Bayesian view:** with flat Beta(1,1) priors, the probability that B beats A and the expected loss of picking the wrong arm.
4. **Practical significance:** a change can be real but too small to be worth shipping.
5. **Skewed metrics:** Mann-Whitney test and bootstrap intervals for medians.
6. **Power analysis:** users needed before a test starts, so it isn't stopped too early.
7. **CUPED:** variance reduction with pre-experiment data.

Data: Cookie Cats mobile-game experiment (public dataset). Code: `abtest.py`, tested with pytest.
""")
