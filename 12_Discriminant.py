import streamlit as st
import pandas as pd
import numpy as np
import io

st.title("⚖️ AHP (계층분석법)")
st.markdown("의사결정 기준의 가중치를 체계적으로 산출합니다.")

# --- RI 값 ---
RI_TABLE = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32,
            8: 1.41, 9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59}

SCALE_DESC = {
    1: "동등하게 중요",
    3: "약간 더 중요",
    5: "상당히 더 중요",
    7: "매우 더 중요",
    9: "극히 더 중요",
    2: "1과 3 사이", 4: "3과 5 사이", 6: "5와 7 사이", 8: "7과 9 사이"
}

# --- 입력 방식 선택 ---
st.markdown("### 1️⃣ 평가 기준 입력")
input_mode = st.radio("입력 방식", ["직접 입력", "파일 업로드 (쌍대비교 행렬)"], horizontal=True)

if input_mode == "직접 입력":
    default_criteria = "비용, 품질, 납기, 서비스"
    criteria_input = st.text_input("평가 기준 (쉼표로 구분)", value=default_criteria)
    criteria = [c.strip() for c in criteria_input.split(",") if c.strip()]
    
    if len(criteria) < 2:
        st.warning("최소 2개 이상의 기준을 입력해 주세요.")
        st.stop()
    
    n = len(criteria)
    
    st.markdown("### 2️⃣ 쌍대비교")
    st.markdown("각 기준 쌍에 대해 상대적 중요도를 평가해 주세요.")
    
    st.markdown("""
    <style>
    .scale-help {font-size: 0.85em; color: #666;}
    </style>
    <div class="scale-help">
    📏 <b>척도 안내:</b> 1=동등 | 3=약간 중요 | 5=상당히 중요 | 7=매우 중요 | 9=극히 중요 (중간값 2,4,6,8 사용 가능)
    </div>
    """, unsafe_allow_html=True)
    
    matrix = np.ones((n, n))
    
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
    
    cols_per_row = min(3, len(pairs))
    
    for idx in range(0, len(pairs), cols_per_row):
        cols = st.columns(cols_per_row)
        for c_idx, (i, j) in enumerate(pairs[idx:idx + cols_per_row]):
            with cols[c_idx]:
                val = st.slider(
                    f"**{criteria[i]}** vs **{criteria[j]}**",
                    min_value=-9, max_value=9, value=1,
                    help=f"양수: {criteria[i]}가 더 중요 | 음수: {criteria[j]}가 더 중요",
                    key=f"ahp_{i}_{j}"
                )
                if val > 0:
                    matrix[i][j] = val
                    matrix[j][i] = 1.0 / val
                elif val < 0:
                    matrix[i][j] = 1.0 / abs(val)
                    matrix[j][i] = abs(val)
                else:
                    matrix[i][j] = 1
                    matrix[j][i] = 1

else:
    uploaded = st.file_uploader("쌍대비교 행렬 파일 업로드 (CSV/Excel)", type=["csv", "xlsx"])
    if uploaded:
        raw = pd.read_csv(uploaded) if uploaded.name.endswith(".csv") else pd.read_excel(uploaded)
        criteria = list(raw.columns[1:]) if not raw.columns[0].startswith("Unnamed") else list(raw.columns)
        matrix = raw.iloc[:, 1:].values.astype(float) if not raw.columns[0].startswith("Unnamed") else raw.values.astype(float)
        n = len(criteria)
    else:
        st.info("첫 번째 열은 기준명, 나머지 열은 쌍대비교 값인 정방행렬을 업로드해 주세요.")
        st.stop()

# --- 쌍대비교 행렬 표시 ---
st.markdown("### 📋 쌍대비교 행렬")
matrix_df = pd.DataFrame(matrix, index=criteria, columns=criteria).round(3)
st.dataframe(matrix_df, use_container_width=True)

# --- AHP 계산 ---
def ahp_analysis(matrix, criteria):
    n = len(criteria)
    
    # 고유벡터법으로 가중치 산출
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues.real)
    lambda_max = eigenvalues[max_idx].real
    weights = eigenvectors[:, max_idx].real
    weights = weights / weights.sum()
    
    # 일관성 검증
    CI = (lambda_max - n) / (n - 1) if n > 1 else 0
    RI = RI_TABLE.get(n, 1.59)
    CR = CI / RI if RI > 0 else 0
    
    return weights, lambda_max, CI, CR, RI

if st.button("🚀 AHP 분석 실행", type="primary", use_container_width=True):
    weights, lambda_max, CI, CR, RI = ahp_analysis(matrix, criteria)
    
    st.markdown("### 📊 분석 결과")
    
    # 가중치 테이블
    weight_df = pd.DataFrame({
        "평가 기준": criteria,
        "가중치": [round(w, 4) for w in weights],
        "가중치(%)": [f"{w*100:.1f}%" for w in weights],
        "순위": [int(r) for r in (len(weights) - np.argsort(np.argsort(weights)))]
    })
    st.dataframe(weight_df, use_container_width=True)
    
    # 가중치 차트
    st.markdown("### 📊 가중치 시각화")
    chart_df = pd.DataFrame({"기준": criteria, "가중치": weights}).set_index("기준")
    st.bar_chart(chart_df)
    
    # 일관성 검증
    st.markdown("### ✅ 일관성 검증")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("λ_max", f"{lambda_max:.4f}")
    col2.metric("CI", f"{CI:.4f}")
    col3.metric("RI", f"{RI:.2f}")
    col4.metric("CR", f"{CR:.4f}")
    
    if CR <= 0.1:
        st.success(f"✅ CR = {CR:.4f} ≤ 0.1 → **일관성이 충족**됩니다. 결과를 신뢰할 수 있습니다.")
    else:
        st.error(f"❌ CR = {CR:.4f} > 0.1 → **일관성이 부족**합니다. 쌍대비교를 재검토해 주세요.")
    
    # 다운로드
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        weight_df.to_excel(writer, sheet_name="가중치", index=False)
        matrix_df.to_excel(writer, sheet_name="쌍대비교행렬")
        summary = pd.DataFrame({
            "항목": ["λ_max", "CI", "RI", "CR", "일관성 판정"],
            "값": [lambda_max, CI, RI, CR, "충족" if CR <= 0.1 else "부족"]
        })
        summary.to_excel(writer, sheet_name="일관성검증", index=False)
    
    st.download_button("📥 결과 다운로드 (Excel)", buffer.getvalue(),
                       file_name="AHP_결과.xlsx", mime="application/vnd.ms-excel")
