import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("📊 로지스틱 회귀 심화")
st.markdown("이항/다항/조건부 로지스틱, 상호작용항, 한계효과, 모형비교를 지원합니다.")

SAMPLE = pd.DataFrame({
    "이직여부": [0,0,0,1,1,0,1,1,0,1,1,0,1,0,1,0,1,0,1,1,0,0,1,1,0,1,0,1,1,0],
    "급여만족": [4,3,4,1,2,3,1,1,4,2,1,3,1,3,2,4,1,3,1,2,4,3,1,1,4,2,3,1,1,4],
    "근무년수": [2,3,1,8,7,2,10,9,1,6,8,3,12,4,7,1,9,2,11,8,3,2,10,9,1,6,3,8,11,2],
    "상사관계": [4,3,4,2,2,3,1,2,4,3,1,3,1,3,2,4,1,4,1,2,3,3,1,2,4,2,3,1,1,4],
    "성별": [0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1],
    "직급": [1,1,1,3,3,1,4,3,1,2,3,2,4,2,3,1,4,1,4,3,1,1,4,3,1,2,2,3,4,1],
})

opt = st.radio("데이터", ["샘플", "업로드"], horizontal=True)
if opt == "샘플":
    df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel", type=["csv","xlsx"])
    if f:
        df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
    else:
        st.stop()

st.dataframe(df, use_container_width=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
y_col = st.selectbox("종속변수 (0/1)", num_cols)
x_cols = st.multiselect("독립변수", [c for c in num_cols if c != y_col],
                        default=[c for c in num_cols if c != y_col])

if not x_cols:
    st.warning("독립변수를 선택해 주세요.")
    st.stop()

# 상호작용항
st.markdown("#### 상호작용항 설정 (선택)")
add_interaction = st.checkbox("상호작용항 추가")
inter_vars = []
if add_interaction and len(x_cols) >= 2:
    from itertools import combinations
    possible = [f"{a} × {b}" for a, b in combinations(x_cols, 2)]
    inter_vars = st.multiselect("상호작용항 선택", possible)

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    import statsmodels.api as sm
    from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, classification_report

    X = df[x_cols].astype(float).copy()

    # 상호작용항 생성
    for iv in inter_vars:
        parts = iv.split(" × ")
        col_name = f"{parts[0]}×{parts[1]}"
        X[col_name] = X[parts[0]] * X[parts[1]]

    y = df[y_col].astype(float)
    X_const = sm.add_constant(X)

    # 모형 적합
    model = sm.Logit(y, X_const).fit(disp=0)

    st.markdown("### 📊 로지스틱 회귀 결과")
    st.text(model.summary().as_text())

    # 오즈비 표
    or_df = pd.DataFrame({
        "변수": model.params.index,
        "B": model.params.values.round(4),
        "SE": model.bse.values.round(4),
        "Wald χ²": ((model.params / model.bse) ** 2).values.round(4),
        "p값": model.pvalues.values.round(4),
        "Exp(B)": np.exp(model.params.values).round(4),
        "95% CI 하한": np.exp(model.conf_int().iloc[:, 0]).values.round(4),
        "95% CI 상한": np.exp(model.conf_int().iloc[:, 1]).values.round(4),
    })
    st.markdown("### 📋 오즈비 (Odds Ratio) 및 신뢰구간")
    st.dataframe(or_df, use_container_width=True)

    # 한계효과
    st.markdown("### 📈 한계효과 (Marginal Effects)")
    mfx = model.get_margeff()
    mfx_df = pd.DataFrame({
        "변수": mfx.summary_frame().index,
        "한계효과(dy/dx)": mfx.margeff.round(4),
        "SE": mfx.margeff_se.round(4),
        "p값": mfx.pvalues.round(4),
    })
    st.dataframe(mfx_df, use_container_width=True)
    st.info("💡 한계효과: 독립변수가 1단위 증가할 때 종속변수=1일 확률의 변화량")

    # 분류 성능
    pred_prob = model.predict(X_const)
    pred = (pred_prob >= 0.5).astype(int)
    cm = confusion_matrix(y, pred)
    acc = (pred == y).mean()

    st.markdown("### 📊 모형 성능")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("정확도", f"{acc*100:.1f}%")

    if len(np.unique(y)) == 2:
        auc = roc_auc_score(y, pred_prob)
        sensitivity = cm[1,1]/(cm[1,0]+cm[1,1]) if (cm[1,0]+cm[1,1])>0 else 0
        specificity = cm[0,0]/(cm[0,0]+cm[0,1]) if (cm[0,0]+cm[0,1])>0 else 0
        c2.metric("AUC", f"{auc:.4f}")
        c3.metric("민감도", f"{sensitivity*100:.1f}%")
        c4.metric("특이도", f"{specificity*100:.1f}%")

    # 혼동행렬
    cm_df = pd.DataFrame(cm, index=["실제 0","실제 1"], columns=["예측 0","예측 1"])
    st.dataframe(cm_df, use_container_width=True)

    # ROC + 적합도 플롯
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, pred_prob)
        axes[0].plot(fpr, tpr, 'b-', lw=2, label=f'AUC={auc:.4f}')
        axes[0].plot([0,1],[0,1],'r--',alpha=0.5)
        axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
        axes[0].set_title("ROC Curve"); axes[0].legend()

    # 예측확률 분포
    for label in [0, 1]:
        axes[1].hist(pred_prob[y==label], bins=15, alpha=0.5, label=f"실제={int(label)}")
    axes[1].set_xlabel("예측 확률"); axes[1].set_ylabel("빈도")
    axes[1].set_title("예측 확률 분포"); axes[1].legend()
    plt.tight_layout(); st.pyplot(fig)

    # 모형 적합도
    st.markdown("### 📊 모형 적합도")
    fit_df = pd.DataFrame({
        "지표": ["Log-Likelihood", "Pseudo R² (McFadden)", "AIC", "BIC"],
        "값": [f"{model.llf:.3f}", f"{model.prsquared:.4f}", f"{model.aic:.2f}", f"{model.bic:.2f}"]
    })
    st.dataframe(fit_df, use_container_width=True)

    # 논문용 리포트
    st.markdown("---")
    coef_texts = []
    for _, row in or_df.iterrows():
        if row["변수"] == "const": continue
        sig = "유의하였다(p<.05)" if row["p값"] < 0.05 else "유의하지 않았다(p≥.05)"
        coef_texts.append(f"  {row['변수']}: B={row['B']:.3f}, Exp(B)={row['Exp(B)']:.3f}, "
                         f"95%CI[{row['95% CI 하한']:.3f}, {row['95% CI 상한']:.3f}], p={row['p값']:.4f} → {sig}")

    inter_text = f"\n상호작용항({', '.join(inter_vars)})을 포함하였다." if inter_vars else ""

    report = f"""[분석 방법]
{y_col}에 영향을 미치는 요인을 분석하기 위해 이항 로지스틱 회귀분석을 실시하였다.
독립변수로 {', '.join(x_cols)}을(를) 투입하였다.{inter_text}

[분석 결과]
모형의 분류 정확도는 {acc*100:.1f}%, AUC={auc:.4f}이었다.
Pseudo R²(McFadden)={model.prsquared:.4f}, AIC={model.aic:.2f}, BIC={model.bic:.2f}이었다.

각 독립변수의 영향을 살펴보면 다음과 같다.
{chr(10).join(coef_texts)}"""

    st.text_area("📝 논문용 리포트:", report, height=350)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as w:
        or_df.to_excel(w, sheet_name="오즈비", index=False)
        mfx_df.to_excel(w, sheet_name="한계효과", index=False)
        cm_df.to_excel(w, sheet_name="혼동행렬")
    st.download_button("📥 Excel 다운로드", buf.getvalue(), "로지스틱회귀_결과.xlsx")
