import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use("Agg")
import io

st.title("📆 시계열 분석")

# 샘플: 월별 매출
np.random.seed(42)
dates = pd.date_range("2022-01-01", periods=36, freq="MS")
trend = np.linspace(100, 200, 36)
seasonal = 20 * np.sin(np.arange(36) * 2 * np.pi / 12)
noise = np.random.normal(0, 5, 36)
SAMPLE = pd.DataFrame({"날짜": dates, "매출액": (trend + seasonal + noise).round(1)})

opt = st.radio("데이터", ["샘플 (월별 매출)", "업로드"], horizontal=True)
if opt.startswith("샘플"): df = SAMPLE.copy()
else:
    f = st.file_uploader("CSV/Excel (날짜 열 + 수치 열)", type=["csv","xlsx"])
    if f: df = pd.read_csv(f, parse_dates=[0]) if f.name.endswith(".csv") else pd.read_excel(f)
    else: st.stop()

st.dataframe(df.head(20), use_container_width=True)
date_col = st.selectbox("날짜 열", df.columns, index=0)
value_col = st.selectbox("값 열", [c for c in df.columns if c != date_col])

analysis_types = st.multiselect("분석 항목", ["추세/계절성 분해", "이동평균", "지수평활", "ACF/PACF"], default=["추세/계절성 분해", "이동평균"])

if st.button("🚀 분석 실행", type="primary", use_container_width=True):
    ts = df.set_index(date_col)[value_col].astype(float)

    report_lines = ["[분석 방법]", f"{value_col}에 대한 시계열 분석을 실시하였다.", ""]

    if "추세/계절성 분해" in analysis_types:
        st.markdown("### 📉 시계열 분해")
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            period = st.number_input("계절 주기", 2, 365, 12)
            result = seasonal_decompose(ts, model='additive', period=period)
            fig, axes = plt.subplots(4, 1, figsize=(12, 10))
            result.observed.plot(ax=axes[0]); axes[0].set_title("Observed")
            result.trend.plot(ax=axes[1]); axes[1].set_title("Trend")
            result.seasonal.plot(ax=axes[2]); axes[2].set_title("Seasonal")
            result.resid.plot(ax=axes[3]); axes[3].set_title("Residual")
            plt.tight_layout(); st.pyplot(fig)
            report_lines += [f"시계열 분해(주기={period}) 결과, 추세와 계절 성분이 확인되었다.", ""]
        except Exception as e:
            st.error(f"분해 실패: {e}")

    if "이동평균" in analysis_types:
        st.markdown("### 📊 이동평균")
        window = st.slider("이동평균 기간", 2, min(len(ts)//2, 24), 3)
        ma = ts.rolling(window=window).mean()
        fig, ax = plt.subplots(figsize=(12, 4))
        ts.plot(ax=ax, label="Original", alpha=0.7)
        ma.plot(ax=ax, label=f"MA({window})", linewidth=2)
        ax.legend(); ax.set_title("Moving Average"); st.pyplot(fig)
        report_lines += [f"{window}기간 이동평균을 산출하였다.", ""]

    if "지수평활" in analysis_types:
        st.markdown("### 📈 지수평활")
        alpha = st.slider("평활 계수 (α)", 0.01, 0.99, 0.3)
        ema = ts.ewm(alpha=alpha).mean()
        fig, ax = plt.subplots(figsize=(12, 4))
        ts.plot(ax=ax, label="Original", alpha=0.7)
        ema.plot(ax=ax, label=f"EMA(α={alpha})", linewidth=2, color='red')
        ax.legend(); ax.set_title("Exponential Smoothing"); st.pyplot(fig)
        report_lines += [f"지수평활(α={alpha})을 적용하였다.", ""]

    if "ACF/PACF" in analysis_types:
        st.markdown("### 📐 ACF / PACF")
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(ts.dropna(), ax=ax1, lags=min(20, len(ts)//2-1))
        plot_pacf(ts.dropna(), ax=ax2, lags=min(20, len(ts)//2-1))
        plt.tight_layout(); st.pyplot(fig)
        report_lines += ["자기상관(ACF)과 편자기상관(PACF)을 분석하였다.", ""]

    # 기본 통계
    st.markdown("### 📋 기본 통계")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("관측치 수", len(ts))
    c2.metric("평균", f"{ts.mean():.2f}")
    c3.metric("최소", f"{ts.min():.2f}")
    c4.metric("최대", f"{ts.max():.2f}")

    report = "\n".join(report_lines)
    st.text_area("📝 논문용 리포트:", report, height=200)

    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="xlsxwriter")
    st.download_button("📥 다운로드", buf.getvalue(), "시계열_결과.xlsx")
