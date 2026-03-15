import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("🔄 PROCESS Macro 분석")
st.markdown("Hayes PROCESS 방식의 매개효과, 조절효과, 조건부과정(조절된 매개) 분석을 지원합니다.")
st.markdown("**Bootstrap 신뢰구간** 기반 간접효과 검증을 포함합니다.")

# ===== 샘플 데이터 =====
np.random.seed(42)
n = 200

# X → M → Y 구조 + W(조절변수)
X = np.random.normal(3.5, 0.8, n)
W = np.random.normal(3.0, 1.0, n)
M = 0.8 * X + 0.3 * W + np.random.normal(0, 0.6, n)
Y = 0.5 * M + 0.3 * X + 0.2 * W + 0.15 * X * W + np.random.normal(0, 0.7, n)

SAMPLE = pd.DataFrame({
    "직무만족(X)": X.round(2),
    "조직몰입(M)": M.round(2),
    "성과(Y)": Y.round(2),
    "리더십(W)": W.round(2),
    "근속년수(V)": np.random.normal(8, 3, n).round(1),
})

st.markdown("---")

analysis = st.selectbox("분석 유형", [
    "Model 4: 단순매개효과 (Simple Mediation)",
    "Model 1: 단순조절효과 (Simple Moderation)",
    "Model 7: 조절된 매개효과 (Moderated Mediation, 전반부)",
    "Model 14: 조절된 매개효과 (Moderated Mediation, 후반부)",
    "Model 8: 조건부과정 (Conditional Process, 전반부+직접)",
    "Model 59: 조절된 매개 (전반부+후반부 동시 조절)",
    "직렬다중매개 (Serial Mediation, 2개 매개)",
    "병렬다중매개 (Parallel Mediation, 2개 매개)",
])

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플":
    df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else:
        st.stop()

st.dataframe(df.head(10), use_container_width=True)
st.caption(f"총 {len(df)}개 관측치")

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# ===== 변수 선택 =====
st.markdown("### 📌 변수 설정")

if "매개" in analysis or "조건부" in analysis or "직렬" in analysis or "병렬" in analysis:
    col1, col2, col3 = st.columns(3)
    with col1:
        x_var = st.selectbox("독립변수 (X)", num_cols, index=0)
    with col2:
        m_var = st.selectbox("매개변수 (M)", [c for c in num_cols if c != x_var], index=0)
    with col3:
        y_var = st.selectbox("종속변수 (Y)", [c for c in num_cols if c not in [x_var, m_var]], index=0)
else:
    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox("독립변수 (X)", num_cols, index=0)
    with col2:
        y_var = st.selectbox("종속변수 (Y)", [c for c in num_cols if c != x_var], index=0)
    m_var = None

w_var = None
v_var = None
m2_var = None

if "조절" in analysis or "조건부" in analysis or "Model 1" in analysis:
    remaining = [c for c in num_cols if c not in [x_var, m_var, y_var]]
    w_var = st.selectbox("조절변수 (W)", remaining, index=0 if remaining else 0)

if "59" in analysis:
    remaining2 = [c for c in num_cols if c not in [x_var, m_var, y_var, w_var]]
    if remaining2:
        v_var = st.selectbox("2차 조절변수 (V)", remaining2, index=0)

if "직렬" in analysis or "병렬" in analysis:
    remaining = [c for c in num_cols if c not in [x_var, m_var, y_var]]
    m2_var = st.selectbox("매개변수 2 (M2)", remaining, index=0 if remaining else 0)

# 공변량
covariates = st.multiselect("공변량 (선택사항)", 
    [c for c in num_cols if c not in [x_var, m_var, y_var, w_var, v_var, m2_var]])

# Bootstrap 설정
n_boot = st.slider("Bootstrap 반복 횟수", 1000, 10000, 5000, 1000)
ci_level = st.selectbox("신뢰구간 수준", [0.90, 0.95, 0.99], index=1)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    import statsmodels.api as sm
    from scipy import stats as sp_stats

    def ols_fit(y_data, x_data_dict):
        """OLS 회귀 실행"""
        X_df = pd.DataFrame(x_data_dict)
        X_c = sm.add_constant(X_df)
        return sm.OLS(y_data, X_c).fit()

    def bootstrap_indirect(df, x, m, y, w=None, interaction_xw_on_m=False,
                           interaction_xw_on_y=False, m2=None, serial=False,
                           n_boot=5000, ci=0.95):
        """Bootstrap 간접효과 신뢰구간"""
        indirect_effects = []
        alpha = 1 - ci

        for _ in range(n_boot):
            sample = df.sample(n=len(df), replace=True)
            try:
                # a 경로: X → M
                a_vars = {x: sample[x]}
                if w and interaction_xw_on_m:
                    a_vars[w] = sample[w]
                    a_vars[f"{x}×{w}"] = sample[x] * sample[w]
                for cv in covariates:
                    a_vars[cv] = sample[cv]
                a_model = ols_fit(sample[m], a_vars)
                a = a_model.params.get(x, 0)

                # b 경로: M → Y (controlling X)
                b_vars = {m: sample[m], x: sample[x]}
                if w and interaction_xw_on_y:
                    b_vars[w] = sample[w]
                    b_vars[f"{m}×{w}"] = sample[m] * sample[w]
                for cv in covariates:
                    b_vars[cv] = sample[cv]

                if m2 and serial:
                    # 직렬: X→M→M2→Y
                    a2_vars = {x: sample[x], m: sample[m]}
                    for cv in covariates:
                        a2_vars[cv] = sample[cv]
                    a2_model = ols_fit(sample[m2], a2_vars)
                    d = a2_model.params.get(m, 0)

                    b_vars[m2] = sample[m2]
                    b_model = ols_fit(sample[y], b_vars)
                    b2 = b_model.params.get(m2, 0)
                    b = b_model.params.get(m, 0)
                    indirect_effects.append(a * d * b2)  # serial indirect
                elif m2 and not serial:
                    # 병렬: X→M→Y, X→M2→Y
                    a2_vars = {x: sample[x]}
                    for cv in covariates:
                        a2_vars[cv] = sample[cv]
                    a2_model = ols_fit(sample[m2], a2_vars)
                    a2 = a2_model.params.get(x, 0)

                    b_vars[m2] = sample[m2]
                    b_model = ols_fit(sample[y], b_vars)
                    b = b_model.params.get(m, 0)
                    b2 = b_model.params.get(m2, 0)
                    indirect_effects.append(a * b + a2 * b2)  # total indirect
                else:
                    b_model = ols_fit(sample[y], b_vars)
                    b = b_model.params.get(m, 0)
                    indirect_effects.append(a * b)
            except Exception:
                continue

        indirect_effects = np.array(indirect_effects)
        lo = np.percentile(indirect_effects, (alpha / 2) * 100)
        hi = np.percentile(indirect_effects, (1 - alpha / 2) * 100)
        return indirect_effects, indirect_effects.mean(), lo, hi

    def show_regression_table(model, title):
        """회귀 결과 표 출력"""
        st.markdown(f"#### {title}")
        res = pd.DataFrame({
            "변수": model.params.index,
            "B": model.params.values.round(4),
            "SE": model.bse.values.round(4),
            "t": model.tvalues.values.round(4),
            "p": model.pvalues.values.round(4),
            "LLCI": model.conf_int().iloc[:, 0].values.round(4),
            "ULCI": model.conf_int().iloc[:, 1].values.round(4),
        })
        st.dataframe(res, use_container_width=True)
        return res

    def show_model_fit(model, label=""):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"R² {label}", f"{model.rsquared:.4f}")
        c2.metric(f"Adj.R² {label}", f"{model.rsquared_adj:.4f}")
        c3.metric(f"F {label}", f"{model.fvalue:.3f}")
        c4.metric(f"p {label}", f"{model.f_pvalue:.4f}")

    # ========================================
    # MODEL 4: 단순매개
    # ========================================
    if "Model 4" in analysis:
        st.markdown("## 📊 Model 4: 단순매개효과 분석")
        st.markdown(f"**{x_var} → {m_var} → {y_var}**")

        # a 경로
        a_vars = {x_var: df[x_var]}
        for cv in covariates: a_vars[cv] = df[cv]
        model_m = ols_fit(df[m_var], a_vars)
        st.markdown("---")
        show_model_fit(model_m, "(M 모형)")
        res_a = show_regression_table(model_m, f"경로 a: {x_var} → {m_var}")
        a = model_m.params[x_var]

        # b, c' 경로
        b_vars = {m_var: df[m_var], x_var: df[x_var]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y 모형)")
        res_b = show_regression_table(model_y, f"경로 b,c': {m_var},{x_var} → {y_var}")
        b = model_y.params[m_var]
        c_prime = model_y.params[x_var]

        # 총효과 (c)
        c_vars = {x_var: df[x_var]}
        for cv in covariates: c_vars[cv] = df[cv]
        model_total = ols_fit(df[y_var], c_vars)
        c_total = model_total.params[x_var]

        # Bootstrap 간접효과
        st.markdown("---")
        st.markdown("### 🔄 간접효과 (Bootstrap)")
        boot_effects, ab_mean, ab_lo, ab_hi = bootstrap_indirect(
            df, x_var, m_var, y_var, n_boot=n_boot, ci=ci_level)

        significant = not (ab_lo <= 0 <= ab_hi)

        effect_df = pd.DataFrame({
            "효과": ["총효과 (c)", "직접효과 (c')", "간접효과 (a×b)"],
            "계수": [round(c_total, 4), round(c_prime, 4), round(ab_mean, 4)],
            "Boot SE": ["-", "-", round(boot_effects.std(), 4)],
            f"Boot LLCI ({ci_level*100:.0f}%)": ["-", "-", round(ab_lo, 4)],
            f"Boot ULCI ({ci_level*100:.0f}%)": ["-", "-", round(ab_hi, 4)],
            "유의": ["-", "-", "✅ 유의" if significant else "❌ 비유의"],
        })
        st.dataframe(effect_df, use_container_width=True)

        if significant:
            st.success(f"✅ 간접효과가 유의합니다. 신뢰구간 [{ab_lo:.4f}, {ab_hi:.4f}]에 0이 포함되지 않습니다.")
            # 매개효과 비율
            if abs(c_total) > 0.001:
                ratio = (ab_mean / c_total) * 100
                st.metric("매개효과 비율", f"{ratio:.1f}%")
                if abs(c_prime) > 0.001 and model_y.pvalues[x_var] < 0.05:
                    st.info("💡 직접효과도 유의 → **부분매개(Partial Mediation)**")
                else:
                    st.info("💡 직접효과 비유의 → **완전매개(Full Mediation)**")
        else:
            st.warning("❌ 간접효과가 유의하지 않습니다. 매개효과가 확인되지 않았습니다.")

        # 간접효과 분포
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].hist(boot_effects, bins=50, color='#42a5f5', edgecolor='white', alpha=0.8)
        axes[0].axvline(x=ab_lo, color='r', linestyle='--', label=f'LLCI={ab_lo:.4f}')
        axes[0].axvline(x=ab_hi, color='r', linestyle='--', label=f'ULCI={ab_hi:.4f}')
        axes[0].axvline(x=0, color='k', linestyle='-', alpha=0.3)
        axes[0].set_title("Bootstrap 간접효과 분포"); axes[0].legend()

        # 경로 계수 시각화
        labels = ['a (X→M)', 'b (M→Y)', "c' (X→Y)", 'a×b']
        values = [a, b, c_prime, ab_mean]
        colors = ['#42a5f5', '#66bb6a', '#ff7043', '#ab47bc']
        axes[1].barh(labels, values, color=colors)
        axes[1].axvline(x=0, color='k', linestyle='-', alpha=0.3)
        axes[1].set_title("경로 계수")
        plt.tight_layout(); st.pyplot(fig)

        report = f"""[분석 방법]
{x_var}이(가) {y_var}에 미치는 영향에서 {m_var}의 매개효과를 검증하기 위해 Hayes(2018)의 PROCESS Model 4를 적용하였다.
Bootstrap {n_boot}회 반복, {ci_level*100:.0f}% 신뢰구간을 사용하였다.

[분석 결과]
1. {x_var} → {m_var} (경로 a): B={a:.4f}, p={model_m.pvalues[x_var]:.4f}
2. {m_var} → {y_var} (경로 b): B={b:.4f}, p={model_y.pvalues[m_var]:.4f}
3. {x_var} → {y_var} 직접효과 (c'): B={c_prime:.4f}, p={model_y.pvalues[x_var]:.4f}
4. 총효과 (c): B={c_total:.4f}
5. 간접효과 (a×b): B={ab_mean:.4f}, Boot SE={boot_effects.std():.4f}, {ci_level*100:.0f}% CI [{ab_lo:.4f}, {ab_hi:.4f}]

간접효과 신뢰구간에 0이 {'포함되지 않아 매개효과가 유의하였다' if significant else '포함되어 매개효과가 유의하지 않았다'}.
{f'매개효과 비율은 {ratio:.1f}%로, ' + ('부분매개가 확인되었다.' if abs(c_prime) > 0.001 and model_y.pvalues[x_var] < 0.05 else '완전매개가 확인되었다.') if significant and abs(c_total) > 0.001 else ''}"""

    # ========================================
    # MODEL 1: 단순조절
    # ========================================
    elif "Model 1" in analysis:
        st.markdown("## 📊 Model 1: 단순조절효과 분석")
        st.markdown(f"**{x_var} × {w_var} → {y_var}**")

        df["XW"] = df[x_var] * df[w_var]
        mod_vars = {x_var: df[x_var], w_var: df[w_var], f"{x_var}×{w_var}": df["XW"]}
        for cv in covariates: mod_vars[cv] = df[cv]
        model = ols_fit(df[y_var], mod_vars)

        show_model_fit(model)
        res = show_regression_table(model, "조절효과 회귀모형")

        int_p = model.pvalues.get(f"{x_var}×{w_var}", 1)
        int_b = model.params.get(f"{x_var}×{w_var}", 0)

        st.markdown("---")
        if int_p < 0.05:
            st.success(f"✅ 상호작용효과 유의: B={int_b:.4f}, p={int_p:.4f}")
        else:
            st.warning(f"❌ 상호작용효과 비유의: B={int_b:.4f}, p={int_p:.4f}")

        # Johnson-Neyman / 조건부 효과
        st.markdown("### 📈 조건부 효과 (Conditional Effects)")
        w_mean = df[w_var].mean()
        w_sd = df[w_var].std()
        w_levels = {"M-1SD": w_mean - w_sd, "M": w_mean, "M+1SD": w_mean + w_sd}

        cond_effects = []
        b_x = model.params[x_var]
        b_xw = model.params[f"{x_var}×{w_var}"]
        for label, w_val in w_levels.items():
            effect = b_x + b_xw * w_val
            # SE 근사 (delta method)
            cov_matrix = model.cov_params()
            se = np.sqrt(cov_matrix.loc[x_var, x_var] +
                        w_val**2 * cov_matrix.loc[f"{x_var}×{w_var}", f"{x_var}×{w_var}"] +
                        2 * w_val * cov_matrix.loc[x_var, f"{x_var}×{w_var}"])
            t_val = effect / se
            p_val = 2 * (1 - sp_stats.t.cdf(abs(t_val), model.df_resid))
            cond_effects.append({
                f"{w_var} 수준": label,
                f"{w_var} 값": round(w_val, 3),
                "효과": round(effect, 4),
                "SE": round(se, 4),
                "t": round(t_val, 4),
                "p": round(p_val, 4),
                "유의": "✅" if p_val < 0.05 else "❌",
            })
        st.dataframe(pd.DataFrame(cond_effects), use_container_width=True)

        # 상호작용 플롯
        fig, ax = plt.subplots(figsize=(8, 6))
        x_range = np.linspace(df[x_var].min(), df[x_var].max(), 100)
        colors = ['#1976d2', '#388e3c', '#d32f2f']
        for (label, w_val), color in zip(w_levels.items(), colors):
            y_pred = model.params['const'] + b_x * x_range + model.params[w_var] * w_val + b_xw * x_range * w_val
            ax.plot(x_range, y_pred, '-', color=color, lw=2, label=f'{w_var}={label} ({w_val:.2f})')
        ax.set_xlabel(x_var); ax.set_ylabel(y_var)
        ax.set_title("조절효과 상호작용 플롯"); ax.legend()
        plt.tight_layout(); st.pyplot(fig)

        # Johnson-Neyman
        st.markdown("### 🔍 Johnson-Neyman 유의 영역")
        w_range = np.linspace(df[w_var].min(), df[w_var].max(), 200)
        jn_effects = []
        jn_sig = []
        for wv in w_range:
            eff = b_x + b_xw * wv
            se = np.sqrt(cov_matrix.loc[x_var, x_var] +
                        wv**2 * cov_matrix.loc[f"{x_var}×{w_var}", f"{x_var}×{w_var}"] +
                        2 * wv * cov_matrix.loc[x_var, f"{x_var}×{w_var}"])
            t_val = eff / se
            p_val = 2 * (1 - sp_stats.t.cdf(abs(t_val), model.df_resid))
            jn_effects.append(eff)
            jn_sig.append(p_val < 0.05)

        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(w_range, jn_effects, 'b-', lw=2)
        ax2.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        for i in range(len(w_range)):
            if jn_sig[i]:
                ax2.axvspan(w_range[max(0,i-1)], w_range[min(len(w_range)-1,i)], alpha=0.05, color='green')
        ax2.set_xlabel(w_var); ax2.set_ylabel(f"{x_var}의 조건부 효과")
        ax2.set_title("Johnson-Neyman Plot (녹색=유의 영역)")
        plt.tight_layout(); st.pyplot(fig2)

        report = f"""[분석 방법]
{x_var}이(가) {y_var}에 미치는 영향에서 {w_var}의 조절효과를 검증하기 위해 Hayes(2018)의 PROCESS Model 1을 적용하였다.

[분석 결과]
상호작용효과({x_var}×{w_var}): B={int_b:.4f}, t={model.tvalues[f"{x_var}×{w_var}"]:.4f}, p={int_p:.4f}
→ 조절효과가 {'유의하였다' if int_p<0.05 else '유의하지 않았다'}.
R²={model.rsquared:.4f}, F={model.fvalue:.3f}, p={model.f_pvalue:.4f}

조건부 효과:
{chr(10).join([f"  {w_var}={ce[f'{w_var} 수준']}({ce[f'{w_var} 값']:.2f}): B={ce['효과']:.4f}, p={ce['p']:.4f}" for ce in cond_effects])}"""

    # ========================================
    # MODEL 7: 조절된 매개 (전반부)
    # ========================================
    elif "Model 7" in analysis:
        st.markdown("## 📊 Model 7: 조절된 매개효과 (전반부 조절)")
        st.markdown(f"**{x_var} → {m_var} → {y_var}**, {w_var}가 X→M 경로를 조절")

        # a 경로 (조절됨)
        df["XW"] = df[x_var] * df[w_var]
        a_vars = {x_var: df[x_var], w_var: df[w_var], f"{x_var}×{w_var}": df["XW"]}
        for cv in covariates: a_vars[cv] = df[cv]
        model_m = ols_fit(df[m_var], a_vars)
        show_model_fit(model_m, "(M 모형)")
        show_regression_table(model_m, f"경로 a: {x_var}×{w_var} → {m_var}")

        # b 경로
        b_vars = {m_var: df[m_var], x_var: df[x_var]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y 모형)")
        show_regression_table(model_y, f"경로 b,c': {m_var},{x_var} → {y_var}")

        b = model_y.params[m_var]
        a1 = model_m.params[x_var]
        a3 = model_m.params.get(f"{x_var}×{w_var}", 0)

        # 조건부 간접효과
        st.markdown("---")
        st.markdown("### 🔄 조건부 간접효과")
        w_mean = df[w_var].mean(); w_sd = df[w_var].std()
        w_levels = {"M-1SD": w_mean - w_sd, "M": w_mean, "M+1SD": w_mean + w_sd}

        cond_indirect = []
        for label, w_val in w_levels.items():
            # Bootstrap at this W level
            ind_effects = []
            for _ in range(n_boot):
                s = df.sample(n=len(df), replace=True)
                try:
                    s_xw = s[x_var] * s[w_var]
                    a_v = {x_var: s[x_var], w_var: s[w_var], f"{x_var}×{w_var}": s_xw}
                    for cv in covariates: a_v[cv] = s[cv]
                    am = ols_fit(s[m_var], a_v)
                    cond_a = am.params[x_var] + am.params.get(f"{x_var}×{w_var}", 0) * w_val

                    b_v = {m_var: s[m_var], x_var: s[x_var]}
                    for cv in covariates: b_v[cv] = s[cv]
                    bm = ols_fit(s[y_var], b_v)
                    ind_effects.append(cond_a * bm.params[m_var])
                except:
                    continue
            ind_arr = np.array(ind_effects)
            lo = np.percentile(ind_arr, ((1-ci_level)/2)*100)
            hi = np.percentile(ind_arr, (1-(1-ci_level)/2)*100)
            sig = not (lo <= 0 <= hi)
            cond_indirect.append({
                f"{w_var}": label, "값": round(w_val, 3),
                "간접효과": round(ind_arr.mean(), 4),
                "Boot SE": round(ind_arr.std(), 4),
                "LLCI": round(lo, 4), "ULCI": round(hi, 4),
                "유의": "✅" if sig else "❌",
            })
        st.dataframe(pd.DataFrame(cond_indirect), use_container_width=True)

        # 조절된 매개 지수
        index_mm = a3 * b
        st.metric("조절된 매개 지수 (Index of Moderated Mediation)", f"{index_mm:.4f}")
        st.info("💡 이 지수가 유의하면(Bootstrap CI에 0 미포함) 조절된 매개가 확인됩니다.")

        report = f"""[분석 방법]
{x_var}이(가) {m_var}을(를) 매개로 {y_var}에 미치는 간접효과가 {w_var}에 의해 조절되는지를
검증하기 위해 Hayes(2018)의 PROCESS Model 7을 적용하였다.
Bootstrap {n_boot}회, {ci_level*100:.0f}% 신뢰구간을 사용하였다.

[분석 결과]
조절된 매개 지수: {index_mm:.4f}
{chr(10).join([f"  {w_var}={ci[f'{w_var}']}({ci['값']:.2f}): 간접효과={ci['간접효과']:.4f}, CI[{ci['LLCI']:.4f}, {ci['ULCI']:.4f}] → {'유의' if ci['유의']=='✅' else '비유의'}" for ci in cond_indirect])}"""

    # ========================================
    # MODEL 14: 조절된 매개 (후반부)
    # ========================================
    elif "Model 14" in analysis:
        st.markdown("## 📊 Model 14: 조절된 매개효과 (후반부 조절)")
        st.markdown(f"**{x_var} → {m_var} → {y_var}**, {w_var}가 M→Y 경로를 조절")

        a_vars = {x_var: df[x_var]}
        for cv in covariates: a_vars[cv] = df[cv]
        model_m = ols_fit(df[m_var], a_vars)
        show_model_fit(model_m, "(M 모형)")
        show_regression_table(model_m, f"경로 a: {x_var} → {m_var}")
        a = model_m.params[x_var]

        df["MW"] = df[m_var] * df[w_var]
        b_vars = {m_var: df[m_var], x_var: df[x_var], w_var: df[w_var], f"{m_var}×{w_var}": df["MW"]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y 모형)")
        show_regression_table(model_y, f"경로 b,c': {m_var}×{w_var},{x_var} → {y_var}")

        b1 = model_y.params[m_var]
        b3 = model_y.params.get(f"{m_var}×{w_var}", 0)

        st.markdown("---")
        st.markdown("### 🔄 조건부 간접효과")
        w_mean = df[w_var].mean(); w_sd = df[w_var].std()
        w_levels = {"M-1SD": w_mean - w_sd, "M": w_mean, "M+1SD": w_mean + w_sd}

        cond_indirect = []
        for label, w_val in w_levels.items():
            cond_b = b1 + b3 * w_val
            indirect = a * cond_b
            cond_indirect.append({
                f"{w_var}": label, "값": round(w_val, 3),
                "조건부 b": round(cond_b, 4),
                "간접효과": round(indirect, 4),
            })
        st.dataframe(pd.DataFrame(cond_indirect), use_container_width=True)

        index_mm = a * b3
        st.metric("조절된 매개 지수", f"{index_mm:.4f}")

        report = f"""[분석 방법]
{w_var}가 {m_var}→{y_var} 경로를 조절하는 조절된 매개효과를 검증하기 위해 PROCESS Model 14를 적용하였다.

[분석 결과]
조절된 매개 지수: {index_mm:.4f}
{chr(10).join([f"  {w_var}={ci[f'{w_var}']}({ci['값']:.2f}): 간접효과={ci['간접효과']:.4f}" for ci in cond_indirect])}"""

    # ========================================
    # MODEL 8: 조건부과정
    # ========================================
    elif "Model 8" in analysis:
        st.markdown("## 📊 Model 8: 조건부과정 분석")
        st.markdown(f"**{x_var} → {m_var} → {y_var}**, {w_var}가 X→M 및 X→Y 경로를 동시 조절")

        df["XW"] = df[x_var] * df[w_var]
        a_vars = {x_var: df[x_var], w_var: df[w_var], f"{x_var}×{w_var}": df["XW"]}
        for cv in covariates: a_vars[cv] = df[cv]
        model_m = ols_fit(df[m_var], a_vars)
        show_model_fit(model_m, "(M 모형)")
        show_regression_table(model_m, f"X×W → M")

        b_vars = {m_var: df[m_var], x_var: df[x_var], w_var: df[w_var], f"{x_var}×{w_var}": df["XW"]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y 모형)")
        show_regression_table(model_y, f"M, X×W → Y")

        st.markdown("---")
        st.markdown("### 🔄 조건부 직접효과 & 간접효과")
        w_mean = df[w_var].mean(); w_sd = df[w_var].std()
        w_levels = {"M-1SD": w_mean - w_sd, "M": w_mean, "M+1SD": w_mean + w_sd}

        b = model_y.params[m_var]
        results_table = []
        for label, w_val in w_levels.items():
            cond_a = model_m.params[x_var] + model_m.params.get(f"{x_var}×{w_var}", 0) * w_val
            cond_cprime = model_y.params[x_var] + model_y.params.get(f"{x_var}×{w_var}", 0) * w_val
            indirect = cond_a * b
            results_table.append({
                f"{w_var}": label,
                "조건부 직접효과": round(cond_cprime, 4),
                "조건부 간접효과": round(indirect, 4),
                "총효과": round(cond_cprime + indirect, 4),
            })
        st.dataframe(pd.DataFrame(results_table), use_container_width=True)

        report = f"""[분석 방법]
조건부과정 분석을 위해 PROCESS Model 8을 적용하였다.
{w_var}가 {x_var}→{m_var}, {x_var}→{y_var} 경로를 동시에 조절하는 모형이다.

[분석 결과]
{chr(10).join([f"  {w_var}={r[f'{w_var}']}: 직접={r['조건부 직접효과']:.4f}, 간접={r['조건부 간접효과']:.4f}" for r in results_table])}"""

    # ========================================
    # MODEL 59: 양측 조절된 매개
    # ========================================
    elif "Model 59" in analysis:
        st.markdown("## 📊 Model 59: 양측 조절된 매개효과")
        if not v_var:
            st.warning("2차 조절변수(V)를 선택해 주세요.")
            st.stop()
        st.markdown(f"**{w_var}가 X→M 조절, {v_var}가 M→Y 조절**")

        df["XW"] = df[x_var] * df[w_var]
        a_vars = {x_var: df[x_var], w_var: df[w_var], f"{x_var}×{w_var}": df["XW"]}
        for cv in covariates: a_vars[cv] = df[cv]
        model_m = ols_fit(df[m_var], a_vars)
        show_model_fit(model_m, "(M 모형)")
        show_regression_table(model_m, f"X×W → M")

        df["MV"] = df[m_var] * df[v_var]
        b_vars = {m_var: df[m_var], x_var: df[x_var], v_var: df[v_var], f"{m_var}×{v_var}": df["MV"]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y 모형)")
        show_regression_table(model_y, f"M×V, X → Y")

        st.markdown("---")
        st.markdown("### 조건부 간접효과 매트릭스")
        w_mean = df[w_var].mean(); w_sd = df[w_var].std()
        v_mean = df[v_var].mean(); v_sd = df[v_var].std()

        matrix_data = []
        for wl, wv in {"M-1SD": w_mean-w_sd, "M": w_mean, "M+1SD": w_mean+w_sd}.items():
            for vl, vv in {"M-1SD": v_mean-v_sd, "M": v_mean, "M+1SD": v_mean+v_sd}.items():
                cond_a = model_m.params[x_var] + model_m.params.get(f"{x_var}×{w_var}",0)*wv
                cond_b = model_y.params[m_var] + model_y.params.get(f"{m_var}×{v_var}",0)*vv
                matrix_data.append({w_var: wl, v_var: vl, "간접효과": round(cond_a*cond_b, 4)})
        st.dataframe(pd.DataFrame(matrix_data), use_container_width=True)

        report = f"""[분석 방법]
{w_var}가 전반부(X→M), {v_var}가 후반부(M→Y)를 동시에 조절하는 양측 조절된 매개모형(Model 59)을 적용하였다."""

    # ========================================
    # 직렬다중매개
    # ========================================
    elif "직렬" in analysis:
        st.markdown("## 📊 직렬다중매개 (Serial Mediation)")
        st.markdown(f"**{x_var} → {m_var} → {m2_var} → {y_var}**")

        a1_vars = {x_var: df[x_var]}
        for cv in covariates: a1_vars[cv] = df[cv]
        model_m1 = ols_fit(df[m_var], a1_vars)
        show_model_fit(model_m1, "(M1)")
        show_regression_table(model_m1, f"X → M1")

        a2_vars = {x_var: df[x_var], m_var: df[m_var]}
        for cv in covariates: a2_vars[cv] = df[cv]
        model_m2 = ols_fit(df[m2_var], a2_vars)
        show_model_fit(model_m2, "(M2)")
        show_regression_table(model_m2, f"X, M1 → M2")

        b_vars = {x_var: df[x_var], m_var: df[m_var], m2_var: df[m2_var]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y)")
        show_regression_table(model_y, f"X, M1, M2 → Y")

        # Bootstrap
        st.markdown("---")
        boot_effects, ab_mean, ab_lo, ab_hi = bootstrap_indirect(
            df, x_var, m_var, y_var, m2=m2_var, serial=True, n_boot=n_boot, ci=ci_level)
        sig = not (ab_lo <= 0 <= ab_hi)

        st.markdown("### 🔄 직렬 간접효과 (X→M1→M2→Y)")
        st.metric("간접효과", f"{ab_mean:.4f}")
        st.metric(f"{ci_level*100:.0f}% CI", f"[{ab_lo:.4f}, {ab_hi:.4f}]")
        if sig:
            st.success("✅ 직렬 매개효과 유의")
        else:
            st.warning("❌ 직렬 매개효과 비유의")

        report = f"""[분석 방법]
{x_var}→{m_var}→{m2_var}→{y_var}의 직렬다중매개를 Bootstrap {n_boot}회로 검증하였다.

[결과]
직렬 간접효과: {ab_mean:.4f}, {ci_level*100:.0f}% CI [{ab_lo:.4f}, {ab_hi:.4f}] → {'유의' if sig else '비유의'}"""

    # ========================================
    # 병렬다중매개
    # ========================================
    elif "병렬" in analysis:
        st.markdown("## 📊 병렬다중매개 (Parallel Mediation)")
        st.markdown(f"**{x_var} → {m_var} → {y_var}** 및 **{x_var} → {m2_var} → {y_var}**")

        a1_vars = {x_var: df[x_var]}
        for cv in covariates: a1_vars[cv] = df[cv]
        model_m1 = ols_fit(df[m_var], a1_vars)
        show_model_fit(model_m1, "(M1)")
        show_regression_table(model_m1, f"X → M1")

        a2_vars = {x_var: df[x_var]}
        for cv in covariates: a2_vars[cv] = df[cv]
        model_m2 = ols_fit(df[m2_var], a2_vars)
        show_model_fit(model_m2, "(M2)")
        show_regression_table(model_m2, f"X → M2")

        b_vars = {x_var: df[x_var], m_var: df[m_var], m2_var: df[m2_var]}
        for cv in covariates: b_vars[cv] = df[cv]
        model_y = ols_fit(df[y_var], b_vars)
        show_model_fit(model_y, "(Y)")
        show_regression_table(model_y, f"X, M1, M2 → Y")

        a1 = model_m1.params[x_var]
        a2 = model_m2.params[x_var]
        b1 = model_y.params[m_var]
        b2 = model_y.params[m2_var]

        st.markdown("---")
        st.markdown("### 🔄 개별 간접효과 (Bootstrap)")

        # M1 경로
        boot1, mean1, lo1, hi1 = bootstrap_indirect(df, x_var, m_var, y_var, n_boot=n_boot, ci=ci_level)
        sig1 = not (lo1 <= 0 <= hi1)

        # M2 경로
        boot2, mean2, lo2, hi2 = bootstrap_indirect(df, x_var, m2_var, y_var, n_boot=n_boot, ci=ci_level)
        sig2 = not (lo2 <= 0 <= hi2)

        ind_df = pd.DataFrame([
            {"경로": f"X→{m_var}→Y", "간접효과": round(a1*b1, 4),
             "Boot LLCI": round(lo1, 4), "Boot ULCI": round(hi1, 4), "유의": "✅" if sig1 else "❌"},
            {"경로": f"X→{m2_var}→Y", "간접효과": round(a2*b2, 4),
             "Boot LLCI": round(lo2, 4), "Boot ULCI": round(hi2, 4), "유의": "✅" if sig2 else "❌"},
            {"경로": "총 간접효과", "간접효과": round(a1*b1 + a2*b2, 4),
             "Boot LLCI": "-", "Boot ULCI": "-", "유의": "-"},
        ])
        st.dataframe(ind_df, use_container_width=True)

        report = f"""[분석 방법]
{x_var}이(가) {y_var}에 미치는 영향에서 {m_var}과 {m2_var}의 병렬다중매개효과를 Bootstrap {n_boot}회로 검증하였다.

[결과]
경로1({x_var}→{m_var}→{y_var}): {a1*b1:.4f}, CI[{lo1:.4f},{hi1:.4f}] → {'유의' if sig1 else '비유의'}
경로2({x_var}→{m2_var}→{y_var}): {a2*b2:.4f}, CI[{lo2:.4f},{hi2:.4f}] → {'유의' if sig2 else '비유의'}"""

    # ===== 공통 출력 =====
    st.markdown("---")
    st.text_area("📝 논문용 리포트:", report, height=350)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        if 'effect_df' in dir(): effect_df.to_excel(w, sheet_name="효과분해", index=False)
        if 'or_df' in dir(): or_df.to_excel(w, sheet_name="계수", index=False)
        if 'cond_indirect' in dir():
            pd.DataFrame(cond_indirect).to_excel(w, sheet_name="조건부간접효과", index=False)
        if 'res' in dir(): res.to_excel(w, sheet_name="회귀계수", index=False)
        if 'ind_df' in dir(): ind_df.to_excel(w, sheet_name="간접효과", index=False)
    st.download_button("📥 Excel 다운로드", buf.getvalue(), "PROCESS_결과.xlsx")

    # 경로 다이어그램 (텍스트)
    st.markdown("---")
    st.markdown("### 📐 경로 다이어그램")
    if "Model 4" in analysis:
        st.code(f"""
        a={a:.3f}           b={b:.3f}
  [{x_var}] ──────→ [{m_var}] ──────→ [{y_var}]
       │                                 ↑
       └─────────── c'={c_prime:.3f} ───────┘
       
  간접효과(a×b) = {ab_mean:.4f}  {'✅ 유의' if significant else '❌ 비유의'}
  총효과(c) = {c_total:.4f}
        """)
    elif "Model 1" in analysis:
        st.code(f"""
              [{w_var}]
                 │
                 ↓ (조절)
  [{x_var}] ──────────→ [{y_var}]
  
  상호작용(X×W): B={int_b:.4f}, p={int_p:.4f}
        """)
    elif "Model 7" in analysis:
        st.code(f"""
              [{w_var}]
                 │
                 ↓ (조절)
  [{x_var}] ──→ [{m_var}] ──→ [{y_var}]
  
  조절된 매개 지수: {index_mm:.4f}
        """)
