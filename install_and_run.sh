import streamlit as st

st.set_page_config(page_title="JH 경영분석 도구", page_icon="📊", layout="wide")

st.title("📊 JH 경영분석 도구")
st.markdown("### 금오공과대학교 경영학과")
st.markdown("**20가지 통계·머신러닝 분석 기법**을 초보자도 쉽게 사용할 수 있는 올인원 도구입니다.")
st.markdown("👈 **왼쪽 사이드바**에서 원하는 분석을 선택하세요.")

st.markdown("---")

st.markdown("#### 🔧 의사결정 분석")
tools_decision = [
    ("📈", "DEA (자료포락분석)", "DMU의 상대적 효율성 측정, CCR/BCC 모델"),
    ("⚖️", "AHP (계층분석법)", "의사결정 기준 가중치 산출, 일관성 검증(CR)"),
    ("🕸️", "SNA (사회네트워크분석)", "중심성 분석, 커뮤니티 탐지, 네트워크 시각화"),
]
cols = st.columns(3)
for i, (icon, name, desc) in enumerate(tools_decision):
    with cols[i]:
        st.markdown(f"**{icon} {name}**")
        st.caption(desc)

st.markdown("#### 📏 기초 통계 분석")
tools_basic = [
    ("📋", "기술통계 & 상관분석", "평균/표준편차/왜도/첨도, 상관행렬, 히트맵"),
    ("📏", "t-검정 & ANOVA", "독립/대응 t-검정, 일원배치 ANOVA + Tukey"),
    ("🔢", "카이제곱 검정", "독립성/적합도 검정, 교차표, Cramer's V"),
    ("🔀", "비모수 검정", "Mann-Whitney, Wilcoxon, Kruskal-Wallis, Friedman"),
]
cols = st.columns(4)
for i, (icon, name, desc) in enumerate(tools_basic):
    with cols[i]:
        st.markdown(f"**{icon} {name}**")
        st.caption(desc)

st.markdown("#### 📐 회귀분석")
tools_reg = [
    ("📐", "회귀분석 (기본)", "단순/다중 선형회귀, 로지스틱 회귀"),
    ("🔬", "다중회귀 심화", "가정진단, 릿지/라쏘/WLS/로버스트, 단계적 회귀"),
    ("📊", "로지스틱 회귀 심화", "오즈비, 한계효과, 상호작용항, ROC/AUC"),
    ("📐", "기타 회귀모형", "GLM, 더미변수, 범주형, 순서, 2SLS, WLS, 분위수, 강건, 최적화척도"),
]
cols = st.columns(4)
for i, (icon, name, desc) in enumerate(tools_reg):
    with cols[i]:
        st.markdown(f"**{icon} {name}**")
        st.caption(desc)

st.markdown("#### 🎯 다변량 분석 & 분류")
tools_multi = [
    ("🧩", "요인분석 (PCA)", "KMO/Bartlett, Varimax 회전, 스크리플롯"),
    ("🎯", "군집분석", "K-Means, 계층적 군집, 엘보우/실루엣"),
    ("🎯", "판별분석 (LDA)", "선형판별, 혼동행렬, 교차검증 정확도"),
    ("📊", "분류 다변량 모형", "다항/순서형 로지스틱, 프로빗 모형"),
]
cols = st.columns(4)
for i, (icon, name, desc) in enumerate(tools_multi):
    with cols[i]:
        st.markdown(f"**{icon} {name}**")
        st.caption(desc)

st.markdown("#### 🔄 PROCESS & 매개/조절 분석")
tools_process = [
    ("🔄", "PROCESS Macro", "매개(Model 4), 조절(Model 1), 조절된 매개(Model 7/14), 조건부과정(Model 8/59), 직렬/병렬 다중매개, Bootstrap CI, Johnson-Neyman"),
]
cols = st.columns(1)
with cols[0]:
    st.markdown(f"**{tools_process[0][0]} {tools_process[0][1]}**")
    st.caption(tools_process[0][2])

st.markdown("#### 🤖 머신러닝 & 고급 분석")
tools_advanced = [
    ("🤖", "통계적 머신러닝", "7개 분류/8개 회귀 모형 비교, 교차검증, 변수중요도"),
    ("📆", "시계열 분석", "추세/계절성 분해, 이동평균, ACF/PACF"),
    ("🧪", "실험설계", "CRD, RCBD, 요인설계, 라틴방격, ANCOVA, 분할구"),
    ("🔍", "가정 검정 (All-in-One)", "정규성/등분산/독립성/다중공선성/선형성/이상치 통합 진단"),
]
cols = st.columns(4)
for i, (icon, name, desc) in enumerate(tools_advanced):
    with cols[i]:
        st.markdown(f"**{icon} {name}**")
        st.caption(desc)

st.markdown("---")
st.markdown("""
##### 📖 사용 방법
1. **왼쪽 사이드바**에서 분석 기법을 클릭합니다.
2. **샘플 데이터**로 바로 테스트하거나, CSV/Excel 파일을 업로드합니다.
3. 옵션을 설정하고 **🚀 분석 실행** 버튼을 클릭합니다.
4. 📝 **논문용 리포트**를 복사하고, 📥 **Excel 다운로드**로 결과를 저장합니다.
""")

st.markdown("---")
st.caption("© 2026 JH 경영분석 도구 | 금오공과대학교 경영학과 | Streamlit + Python")
