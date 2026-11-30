
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import re

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 기본 설정
# --------------------------------------------------

st.set_page_config(
    page_title="산업용 로봇과 산업재해 분석",
    page_icon="🤖",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

ROBOT_FILE = BASE_DIR / "1_로봇_연도별_내수_2004_2025.xlsx"
ACCIDENT_FILE = BASE_DIR / "2_산업재해_연도별_총합_2004_2025.xlsx"


# --------------------------------------------------
# 공통 디자인
# --------------------------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .sub-title {
        font-size: 18px;
        color: #888888;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 12px;
    }

    .info-box {
        padding: 18px;
        border-radius: 10px;
        background-color: rgba(128,128,128,0.10);
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 데이터 불러오기 및 전처리 함수
# --------------------------------------------------

def clean_number(series):
    """쉼표 등이 포함된 숫자 데이터를 숫자형으로 변환"""
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )


def find_year_column(df):
    """연도 열 찾기"""
    for col in df.columns:
        name = str(col).strip().lower()

        if "연도" in name or "년도" in name or name == "year":
            return col

    # 열 이름이 명확하지 않으면 실제 값으로 확인
    for col in df.columns:
        values = clean_number(df[col]).dropna()

        if len(values) > 0:
            year_ratio = values.between(1900, 2100).mean()

            if year_ratio > 0.7:
                return col

    return None


def load_robot_data():
    df = pd.read_excel(ROBOT_FILE)

    year_col = find_year_column(df)

    if year_col is None:
        raise ValueError("로봇 데이터에서 연도 열을 찾을 수 없습니다.")

    demand_col = None

    for col in df.columns:
        if "내수" in str(col):
            demand_col = col
            break

    if demand_col is None:
        raise ValueError("로봇 데이터에서 내수 열을 찾을 수 없습니다.")

    result = pd.DataFrame({
        "연도": clean_number(df[year_col]),
        "로봇내수": clean_number(df[demand_col])
    })

    result = result.dropna(subset=["연도"])
    result["연도"] = result["연도"].astype(int)

    result = result.groupby("연도", as_index=False)["로봇내수"].sum()

    return result


def load_accident_data():
    df = pd.read_excel(ACCIDENT_FILE)

    year_col = find_year_column(df)

    # 1. 연도 열과 재해자 수 열이 함께 있는 형태
    if year_col is not None:
        accident_col = None

        for col in df.columns:
            name = str(col)

            if any(word in name for word in [
                "재해자수", "재해자 수", "재해자", "산업재해자"
            ]):
                accident_col = col
                break

        if accident_col is None:
            candidates = [
                col for col in df.columns
                if col != year_col
                and pd.api.types.is_numeric_dtype(df[col])
            ]

            if len(candidates) == 1:
                accident_col = candidates[0]

        if accident_col is not None:
            result = pd.DataFrame({
                "연도": clean_number(df[year_col]),
                "산업재해자수": clean_number(df[accident_col])
            })

            result = result.dropna(subset=["연도", "산업재해자수"])
            result["연도"] = result["연도"].astype(int)

            # 합계 행이 있는 경우 합계 행을 우선 사용
            for col in df.columns:
                if col != year_col and df[col].astype(str).str.contains(
                    "합계", na=False
                ).any():
                    pass

            result = result.groupby(
                "연도", as_index=False
            )["산업재해자수"].sum()

            return result

    # 2. 연도가 열 이름으로 들어 있는 형태
    year_columns = {}

    for col in df.columns:
        match = re.search(r"(19|20)\d{2}", str(col))

        if match:
            year = int(match.group())

            if 1900 <= year <= 2100:
                year_columns[year] = col

    if year_columns:
        # 합계 행이 있다면 해당 행만 사용
        label_columns = [
            col for col in df.columns
            if col not in year_columns.values()
        ]

        selected_df = df.copy()

        for col in label_columns:
            mask = selected_df[col].astype(str).str.contains(
                "합계|총계|전체", na=False
            )

            if mask.any():
                selected_df = selected_df[mask]
                break

        rows = []

        for year, col in year_columns.items():
            values = clean_number(selected_df[col]).dropna()

            if len(values) > 0:
                rows.append({
                    "연도": year,
                    "산업재해자수": values.sum()
                })

        result = pd.DataFrame(rows)

        if not result.empty:
            return result

    raise ValueError(
        "산업재해 데이터의 형식을 자동으로 확인하지 못했습니다. "
        "엑셀의 열 이름과 표 구조를 확인해야 합니다."
    )


# --------------------------------------------------
# 데이터 준비
# --------------------------------------------------

@st.cache_data
def prepare_data():
    robot = load_robot_data()
    accident = load_accident_data()

    data = pd.merge(
        robot,
        accident,
        on="연도",
        how="inner"
    )

    data = data.sort_values("연도")

    # 분석 대상: 2004~2024년
    data = data[
        (data["연도"] >= 2004)
        & (data["연도"] <= 2024)
    ]

    data = data.dropna(
        subset=["로봇내수", "산업재해자수"]
    )

    return data.reset_index(drop=True)


try:
    data = prepare_data()

except Exception as e:
    st.error(f"데이터를 불러오는 중 오류가 발생했습니다: {e}")
    st.info(
        "엑셀 파일 두 개가 main.py와 같은 code 폴더에 있는지, "
        "파일 이름이 정확한지 확인해 주세요."
    )
    st.stop()


if len(data) < 8:
    st.error("분석에 필요한 데이터가 충분하지 않습니다.")
    st.stop()


# --------------------------------------------------
# 모델 학습 및 평가
# --------------------------------------------------

X = data[["로봇내수"]].values
y = data["산업재해자수"].values

years = data["연도"].values

# 연도순으로 70% 학습, 30% 테스트
split_index = int(len(data) * 0.7)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

test_years = years[split_index:]


models = {
    "선형회귀": LinearRegression(),

    "K-NN 회귀": make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=3)
    ),

    "결정 트리 회귀": DecisionTreeRegressor(
        max_depth=3,
        random_state=42
    )
}


results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    results.append({
        "모델": name,
        "MAE": mean_absolute_error(y_test, prediction),
        "R²": r2_score(y_test, prediction),
        "MSE": mean_squared_error(y_test, prediction)
    })


# 기준선: 학습 데이터의 산업재해자 수 평균
baseline_prediction = np.full(
    len(y_test),
    np.mean(y_train)
)

baseline_mae = mean_absolute_error(
    y_test, baseline_prediction
)

baseline_r2 = r2_score(
    y_test, baseline_prediction
)

baseline_mse = mean_squared_error(
    y_test, baseline_prediction
)


# 최종 선형회귀 모델을 전체 데이터로 다시 학습
final_model = LinearRegression()
final_model.fit(X, y)

full_prediction = final_model.predict(X)

final_mae = mean_absolute_error(y, full_prediction)
final_r2 = r2_score(y, full_prediction)
final_mse = mean_squared_error(y, full_prediction)

slope = final_model.coef_[0]
intercept = final_model.intercept_


# --------------------------------------------------
# 사이드바 메뉴
# --------------------------------------------------

st.sidebar.title("🤖 탐구 보고서")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "페이지 선택",
    [
        "1. 탐구 주제",
        "2. 데이터 보기",
        "3. 기준선 설정",
        "4. 모델 결과",
        "5. 해석과 한계"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("산업용 로봇 도입과 산업재해의 관계 분석")


# ==================================================
# PAGE 1. 탐구 주제
# ==================================================

if page == "1. 탐구 주제":

    st.markdown(
        '<div class="main-title">산업용 로봇 도입은 산업재해자 수를 줄일 수 있을까?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">산업용 로봇 내수 규모와 산업재해자 수의 관계를 회귀분석으로 탐구한다.</div>',
        unsafe_allow_html=True
    )

    st.image(
        "https://images.unsplash.com/photo-1565043589221-1a6fd9ae45c7"
        "?auto=format&fit=crop&w=1400&q=80",
        use_container_width=True
    )

    st.markdown("## 탐구 질문")

    st.markdown("""
    **산업용 로봇의 도입이 증가하면 산업현장의 산업재해자 수는 감소할까?**

    산업용 로봇은 사람이 직접 수행하기 어려운 작업이나 반복적인 작업을
    대신할 수 있다. 이러한 특징이 산업현장의 안전에 어떤 영향을 줄 수
    있는지 궁금해 이 주제를 선정했다.
    """)

    st.markdown("## 탐구 목적")

    st.markdown("""
    산업용 로봇의 내수 규모와 산업재해자 수의 연도별 데이터를 활용하여
    두 변수 사이에 어떤 관계가 나타나는지 확인하고자 한다.

    단순히 그래프를 비교하는 데 그치지 않고 여러 회귀 모델의 예측 결과를
    비교한 뒤, 선형회귀를 최종 모델로 선택하여 관계를 분석한다.
    """)

    st.markdown("## 탐구 진행 과정")

    steps = [
        ("01", "데이터 수집", "로봇 내수와 산업재해자 수의 연도별 자료 수집"),
        ("02", "데이터 전처리", "두 자료의 연도를 맞추고 결측 데이터 제외"),
        ("03", "기준선 설정", "산업재해자 수의 평균을 기준 예측값으로 설정"),
        ("04", "모델 비교", "선형회귀, K-NN, 결정 트리 회귀 비교"),
        ("05", "결과 해석", "회귀 결과와 분석의 한계 확인")
    ]

    for number, title, description in steps:
        st.markdown(f"""
        <div class="info-box">
            <b>{number}. {title}</b><br>
            {description}
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# PAGE 2. 데이터 보기
# ==================================================


# ==================================================
# PAGE 2. 데이터 보기
# ==================================================

elif page == "2. 데이터 보기":

    st.title("📊 데이터 보기")

    st.write(
        "산업용 로봇 내수 규모와 산업재해자 수의 연도별 변화를 확인하고, "
        "두 변수 사이의 관계를 산점도로 살펴본다."
    )

    # 1. 연도별 그래프 2개를 나란히 배치
    st.markdown("## 1. 연도별 데이터 변화")

    col1, col2 = st.columns(2)

    with col1:
        fig_robot = go.Figure()

        fig_robot.add_trace(go.Scatter(
            x=data["연도"],
            y=data["로봇내수"],
            mode="lines+markers",
            name="로봇 내수"
        ))

        fig_robot.update_layout(
            title="연도별 산업용 로봇 내수 규모",
            xaxis_title="연도",
            yaxis_title="로봇 내수 (십억원)",
            height=400
        )

        st.plotly_chart(
            fig_robot,
            use_container_width=True
        )

    with col2:
        fig_accident = go.Figure()

        fig_accident.add_trace(go.Scatter(
            x=data["연도"],
            y=data["산업재해자수"],
            mode="lines+markers",
            name="산업재해자 수"
        ))

        fig_accident.update_layout(
            title="연도별 산업재해자 수",
            xaxis_title="연도",
            yaxis_title="산업재해자 수 (명)",
            height=400
        )

        st.plotly_chart(
            fig_accident,
            use_container_width=True
        )

    # 2. 핵심 산점도
    
# ==================================================
# PAGE 2. 데이터 보기
# ==================================================

elif page == "2. 데이터 보기":

    st.title("📊 데이터 보기")

    st.write(
        "산업용 로봇 내수 규모와 산업재해자 수의 연도별 변화를 확인하고, "
        "두 변수 사이의 관계를 산점도로 살펴본다."
    )

    # 1. 연도별 그래프 2개를 나란히 배치
    st.markdown("## 1. 연도별 데이터 변화")

    col1, col2 = st.columns(2)

    with col1:
        fig_robot = go.Figure()

        fig_robot.add_trace(go.Scatter(
            x=data["연도"],
            y=data["로봇내수"],
            mode="lines+markers",
            name="로봇 내수"
        ))

        fig_robot.update_layout(
            title="연도별 산업용 로봇 내수 규모",
            xaxis_title="연도",
            yaxis_title="로봇 내수 (십억원)",
            height=400
        )

        st.plotly_chart(
            fig_robot,
            use_container_width=True
        )

    with col2:
        fig_accident = go.Figure()

        fig_accident.add_trace(go.Scatter(
            x=data["연도"],
            y=data["산업재해자수"],
            mode="lines+markers",
            name="산업재해자 수"
        ))

        fig_accident.update_layout(
            title="연도별 산업재해자 수",
            xaxis_title="연도",
            yaxis_title="산업재해자 수 (명)",
            height=400
        )

        st.plotly_chart(
            fig_accident,
            use_container_width=True
        )

    # 2. 핵심 산점도
    st.markdown("---")
    st.markdown("## 2. 로봇 내수에 따른 산업재해자 수")

    st.write(
        "로봇 내수 규모를 X축, 산업재해자 수를 Y축으로 설정하여 "
        "두 변수 사이의 관계를 확인한다. 각 점은 하나의 연도를 의미한다."
    )

    fig_scatter = go.Figure()

    fig_scatter.add_trace(go.Scatter(
        x=data["로봇내수"],
        y=data["산업재해자수"],
        mode="markers",
        name="실제 데이터",
        text=data["연도"],
        marker=dict(size=10),
        hovertemplate=
        "연도: %{text}<br>"
        "로봇 내수: %{x:,.2f}<br>"
        "산업재해자 수: %{y:,.0f}명"
        "<extra></extra>"
    ))

    fig_scatter.update_layout(
        title="로봇 내수와 산업재해자 수의 관계",
        xaxis_title="산업용 로봇 내수 규모 (십억원)",
        yaxis_title="산업재해자 수 (명)",
        height=550,
        hovermode="closest"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

    st.info(
        "산점도에서 점들이 오른쪽으로 갈수록 위로 분포한다면 "
        "양의 관계, 아래로 분포한다면 음의 관계가 나타날 가능성이 있다. "
        "정확한 관계는 이후 회귀분석에서 확인한다."
    )

    # 3. 전처리 기준
    st.markdown("---")
    st.markdown("## 3. 데이터 전처리 기준")

    st.write(
        "두 데이터의 수집 기간이 서로 다르기 때문에 "
        "공통으로 비교할 수 있는 연도를 기준으로 전처리했다."
    )

    preprocessing = pd.DataFrame({
        "구분": [
            "1977~1989년",
            "1990~2003년",
            "2004~2024년",
            "2025년"
        ],
        "데이터 상태": [
            "로봇 내수 데이터 결측",
            "로봇 내수 데이터는 있으나 산업재해자 수 데이터 없음",
            "두 데이터 모두 존재",
            "로봇 내수 데이터 결측"
        ],
        "처리 방법": [
            "분석에서 제외",
            "분석에서 제외",
            "최종 분석에 사용",
            "분석에서 제외"
        ]
    })

    st.dataframe(
        preprocessing,
        use_container_width=True,
        hide_index=True
    )

    # 4. 최종 분석 데이터
    st.markdown("---")
    st.markdown("## 4. 최종 분석 데이터")

    st.metric(
        "분석에 사용한 데이터 수",
        f"{len(data)}개 연도"
    )

    st.dataframe(
        data.rename(columns={
            "연도": "연도",
            "로봇내수": "로봇 내수 (십억원)",
            "산업재해자수": "산업재해자 수 (명)"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "※ 두 변수의 데이터가 모두 존재하는 연도만 최종 분석에 사용했다."
    )

    # 3. 전처리 기준
    st.markdown("---")
    st.markdown("## 3. 데이터 전처리 기준")

    st.write(
        "두 데이터의 수집 기간이 서로 다르기 때문에 "
        "공통으로 비교할 수 있는 연도를 기준으로 전처리했다."
    )

    preprocessing = pd.DataFrame({
        "구분": [
            "1977~1989년",
            "1990~2003년",
            "2004~2024년",
            "2025년"
        ],
        "데이터 상태": [
            "로봇 내수 데이터 결측",
            "로봇 내수 데이터는 있으나 산업재해자 수 데이터 없음",
            "두 데이터 모두 존재",
            "로봇 내수 데이터 결측"
        ],
        "처리 방법": [
            "분석에서 제외",
            "분석에서 제외",
            "최종 분석에 사용",
            "분석에서 제외"
        ]
    })

    st.dataframe(
        preprocessing,
        use_container_width=True,
        hide_index=True
    )

    # 4. 최종 분석 데이터
    st.markdown("---")
    st.markdown("## 4. 최종 분석 데이터")

    st.metric(
        "분석에 사용한 데이터 수",
        f"{len(data)}개 연도"
    )

    st.dataframe(
        data.rename(columns={
            "연도": "연도",
            "로봇내수": "로봇 내수 (십억원)",
            "산업재해자수": "산업재해자 수 (명)"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "※ 두 변수의 데이터가 모두 존재하는 연도만 최종 분석에 사용했다."
    )

# ==================================================
# PAGE 3. 기준선 설정
# ==================================================

elif page == "3. 기준선 설정":

    st.title("📏 기준선 설정")

    st.write(
        "회귀 모델의 성능을 판단하려면 먼저 비교 기준이 필요하다. "
        "이번 탐구에서는 산업재해자 수의 평균을 기준선으로 설정했다."
    )

    st.markdown("## 1. 기준선을 설정한 이유")

    st.markdown("""
    회귀 모델이 얼마나 의미 있는 예측을 하는지 확인하려면
    단순한 예측 방법과 비교할 필요가 있다.

    따라서 로봇 내수와 산업재해자 수의 관계를 고려하지 않고,
    학습 데이터에 포함된 산업재해자 수의 평균을 모든 테스트 연도의
    예측값으로 사용하는 방법을 기준선으로 정했다.
    """)

    st.markdown("## 2. 기준선 계산 방법")

    st.latex(r"\text{기준선 예측값} = \frac{\text{학습 데이터의 산업재해자 수 합}}{\text{학습 데이터 연도 수}}")

    st.markdown("""
    먼저 전체 데이터를 연도순으로 정렬한 뒤 앞의 70%를 학습 데이터,
    나머지 30%를 테스트 데이터로 나누었다.

    학습 데이터의 산업재해자 수 평균을 구하고, 그 값을 테스트 데이터의
    모든 연도에 동일하게 적용했다.
    """)

    st.metric(
        "기준선 예측값",
        f"{np.mean(y_train):,.1f}명"
    )

    st.markdown("## 3. 기준선 그래프")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=test_years,
        y=y_test,
        mode="lines+markers",
        name="실제 산업재해자 수"
    ))

    fig.add_trace(go.Scatter(
        x=test_years,
        y=baseline_prediction,
        mode="lines",
        name="기준선 예측값",
        line=dict(dash="dash")
    ))

    fig.update_layout(
        title="실제 산업재해자 수와 기준선 비교",
        xaxis_title="연도",
        yaxis_title="산업재해자 수 (명)",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("## 4. 기준선의 평가")

    baseline_table = pd.DataFrame({
        "평가 지표": ["MAE", "R²", "MSE"],
        "기준선 결과": [
            round(baseline_mae, 3),
            round(baseline_r2, 3),
            round(baseline_mse, 3)
        ]
    })

    st.dataframe(
        baseline_table,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    기준선은 로봇 내수라는 변수를 전혀 사용하지 않는 단순한 예측 방법이다.
    이후 모델들이 이 기준선보다 낮은 예측 오차를 보이는지 확인하여
    로봇 내수 데이터를 활용하는 것이 실제로 도움이 되는지 비교한다.
    """)


# ==================================================
# PAGE 4. 모델 결과
# ==================================================

elif page == "4. 모델 결과":

    st.title("📈 모델 결과")

    st.write(
        "세 가지 회귀 모델을 동일한 학습 데이터와 테스트 데이터로 평가하고, "
        "최종적으로 선형회귀 모델을 이용해 전체 데이터의 관계를 분석했다."
    )

    st.markdown("## 1. 후보 모델 비교")

    st.markdown("""
    이번 탐구에서는 다음 세 가지 모델을 후보로 선정했다.

    - **선형회귀:** 두 변수 사이의 직선 형태의 관계를 분석한다.
    - **K-NN 회귀:** 주변 데이터의 값을 참고하여 예측한다.
    - **결정 트리 회귀:** 데이터의 조건을 나누어 예측값을 결정한다.
    """)

    result_df = pd.DataFrame(results)

    comparison = pd.concat([
        pd.DataFrame([{
            "모델": "기준선",
            "MAE": baseline_mae,
            "R²": baseline_r2,
            "MSE": baseline_mse
        }]),
        result_df
    ], ignore_index=True)

    comparison = comparison.sort_values(
        "MAE"
    ).reset_index(drop=True)

    st.dataframe(
        comparison.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "MAE와 MSE는 작을수록 예측 오차가 작고, R²는 일반적으로 클수록 "
        "테스트 데이터의 변화를 잘 설명한다."
    )

    st.markdown("## 2. 최종 모델 선택")

    st.markdown("""
    세 가지 모델을 비교한 뒤, 이번 탐구에서는 **선형회귀 모델**을
    최종 모델로 선택했다.

    선형회귀는 로봇 내수 규모가 증가하거나 감소할 때 산업재해자 수가
    어떤 방향으로 변하는지 직선의 기울기를 통해 확인할 수 있다는
    장점이 있다. 또한 분석 결과를 그래프로 표현하고 해석하기 쉽다.
    """)

    st.markdown("## 3. 선형회귀 분석 결과")

    col1, col2, col3 = st.columns(3)

    col1.metric("회귀식의 R²", f"{final_r2:.3f}")
    col2.metric("MAE", f"{final_mae:,.2f}")
    col3.metric("MSE", f"{final_mse:,.2f}")

    st.markdown("### 최종 회귀식")

    st.latex(
        rf"y = {slope:.4f}x + {intercept:.2f}"
    )

    if slope > 0:
        st.write(
            f"회귀선의 기울기는 {slope:.4f}로 양수이다. "
            "분석 데이터에서는 로봇 내수가 증가할수록 산업재해자 수도 "
            "증가하는 방향의 선형 관계가 나타났다."
        )

    elif slope < 0:
        st.write(
            f"회귀선의 기울기는 {slope:.4f}로 음수이다. "
            "분석 데이터에서는 로봇 내수가 증가할수록 산업재해자 수가 "
            "감소하는 방향의 선형 관계가 나타났다."
        )

    else:
        st.write(
            "회귀선의 기울기가 0에 가까워 두 변수 사이의 "
            "선형적인 변화가 거의 나타나지 않았다."
        )

    st.markdown("### 실제 데이터와 회귀선")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data["로봇내수"],
        y=data["산업재해자수"],
        mode="markers",
        name="실제 데이터",
        text=data["연도"],
        hovertemplate=
        "연도: %{text}<br>"
        "로봇 내수: %{x}<br>"
        "산업재해자 수: %{y}<extra></extra>"
    ))

    x_line = np.linspace(
        data["로봇내수"].min(),
        data["로봇내수"].max(),
        100
    )

    y_line = final_model.predict(
        x_line.reshape(-1, 1)
    )

    fig.add_trace(go.Scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name="선형회귀선"
    ))

    fig.update_layout(
        title="로봇 내수와 산업재해자 수의 선형회귀 분석",
        xaxis_title="로봇 내수 (십억원)",
        yaxis_title="산업재해자 수 (명)",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 선형회귀 모델과 기준선 비교")

    linear_result = result_df[
        result_df["모델"] == "선형회귀"
    ].iloc[0]

    compare_table = pd.DataFrame({
        "모델": ["기준선", "선형회귀"],
        "MAE": [
            baseline_mae,
            linear_result["MAE"]
        ],
        "R²": [
            baseline_r2,
            linear_result["R²"]
        ],
        "MSE": [
            baseline_mse,
            linear_result["MSE"]
        ]
    })

    st.dataframe(
        compare_table.round(3),
        use_container_width=True,
        hide_index=True
    )

    if linear_result["MAE"] < baseline_mae:
        st.success(
            "테스트 데이터에서 선형회귀의 MAE가 기준선보다 낮아 "
            "평균만 사용하는 기준선보다 오차가 작았다."
        )
    else:
        st.warning(
            "테스트 데이터에서 선형회귀의 MAE가 기준선보다 낮지 않았다. "
            "따라서 로봇 내수를 활용한 선형회귀가 기준선보다 "
            "더 정확하다고 보기 어렵다."
        )


# ==================================================
# PAGE 5. 해석과 한계
# ==================================================

elif page == "5. 해석과 한계":

    st.title("🔍 해석과 한계")

    st.markdown("## 1. 분석 결과 해석")

    if slope > 0:
        direction = "양의 관계"
        interpretation = (
            "로봇 내수가 증가하는 방향과 산업재해자 수가 증가하는 방향이 "
            "함께 나타났다."
        )
    elif slope < 0:
        direction = "음의 관계"
        interpretation = (
            "로봇 내수가 증가하는 방향과 산업재해자 수가 감소하는 방향이 "
            "함께 나타났다."
        )
    else:
        direction = "뚜렷하지 않은 관계"
        interpretation = (
            "로봇 내수의 변화에 따른 산업재해자 수의 선형적인 변화가 "
            "거의 나타나지 않았다."
        )

    st.markdown(f"""
    이번 분석에서 회귀선의 기울기는 **{slope:.4f}**로 나타났다.

    따라서 두 변수 사이에는 **{direction}**가 나타났으며,
    {interpretation}
    """)

    st.markdown("## 2. 기준선과 비교한 결과")

    if linear_result["MAE"] < baseline_mae:
        st.write("""
        선형회귀의 MAE가 기준선보다 낮게 나타났다. 이는 로봇 내수 데이터를
        활용한 선형회귀가 산업재해자 수의 평균만 사용하는 방법보다
        테스트 데이터에서 작은 예측 오차를 보였다는 의미이다.
        """)
    else:
        st.write("""
        선형회귀의 MAE가 기준선보다 낮지 않았다. 따라서 이번 데이터에서는
        로봇 내수 변수를 추가한 것이 단순 평균 예측보다 나은 결과를
        보장하지는 않았다.
        """)

    st.markdown("## 3. 탐구를 통해 알게 된 점")

    st.write("""
    이번 탐구를 통해 산업용 로봇의 도입 규모와 산업재해자 수의 관계를
    실제 연도별 데이터를 이용해 분석할 수 있었다. 또한 하나의 모델만
    사용하는 것이 아니라 여러 모델의 예측 결과를 비교하고,
    기준선을 설정해야 모델의 성능을 더 객관적으로 판단할 수 있다는
    점을 알게 되었다.
    """)

    st.markdown("## 4. 분석의 한계")

    limitations = [
        (
            "다른 요인의 영향",
            "산업재해자 수는 로봇 도입뿐 아니라 산업 규모, 근로자 수, "
            "안전 규정, 작업 환경 등 다양한 요인의 영향을 받는다."
        ),
        (
            "인과관계 판단의 어려움",
            "두 변수 사이에 관계가 나타나더라도 로봇 도입이 "
            "산업재해자 수를 직접 변화시켰다고 단정할 수 없다."
        ),
        (
            "데이터 범위의 한계",
            "2004~2024년의 연도별 데이터만 사용했기 때문에 "
            "더 긴 기간이나 세부 산업별 차이를 충분히 반영하지 못했다."
        ),
        (
            "표본 수의 한계",
            "연도별 자료이므로 분석에 사용한 데이터 수가 많지 않다. "
            "따라서 모델의 결과가 다른 기간에도 동일하게 나타날지는 "
            "추가적인 검증이 필요하다."
        ),
        (
            "모델의 한계",
            "최종 모델인 선형회귀는 두 변수의 관계가 직선 형태라고 "
            "가정한다. 실제 관계가 복잡하거나 비선형적이라면 "
            "정확하게 설명하지 못할 수 있다."
        )
    ]

    for title, description in limitations:
        st.markdown(f"""
        <div class="info-box">
            <b>{title}</b><br>
            {description}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## 5. 최종 결론")

    st.write("""
    이번 탐구에서는 산업용 로봇 내수 규모와 산업재해자 수의 연도별
    데이터를 이용해 두 변수 사이의 관계를 분석했다.

    분석 결과는 로봇 도입이 산업재해를 줄이는지 판단하는 데 참고가 될 수
    있지만, 두 변수만으로 산업재해의 원인을 설명하기는 어렵다.
    앞으로는 근로자 수나 산업별 사고 발생률 등 다른 변수도 함께
    고려한다면 더 정확한 분석이 가능할 것이라고 생각한다.
    """)

    st.caption(
        "본 분석은 관찰된 연도별 데이터의 관계를 확인한 것이며, "
        "로봇 도입이 산업재해를 직접적으로 줄이거나 늘린다는 인과관계를 "
        "증명하는 것은 아니다."
    )
