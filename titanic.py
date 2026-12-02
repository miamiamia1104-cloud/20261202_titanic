"""鐵達尼號生存預測 Streamlit 範例。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).resolve().parent / "titanic_clean.csv"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]


@st.cache_resource
def load_model():
    """讀取清理後的 CSV，建立前處理流程並訓練隨機森林。"""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"找不到資料檔：{DATA_PATH.name}。請先執行 `python prepare_data.py`。"
        )

    data = pd.read_csv(DATA_PATH)
    required = set(FEATURES + ["survived"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"CSV 缺少必要欄位：{', '.join(sorted(missing))}")

    # 數值欄位補中位數、類別欄位補眾數並轉成 one-hot 特徵。
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(data[FEATURES], data["survived"].astype(int))
    return model, len(data)


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
st.title("🚢 鐵達尼號生存預測")
st.write("輸入乘客資料後，隨機森林模型會估計其生存結果。")

try:
    model, row_count = load_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.caption(f"模型使用 {row_count} 筆清理後的 seaborn Titanic 資料訓練。")

with st.form("passenger_form"):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("船票艙等", options=[1, 2, 3], index=2)
        sex = st.selectbox("性別", options=["female", "male"], format_func={"female": "女性", "male": "男性"}.get)
        age = st.slider("年齡", min_value=0.0, max_value=80.0, value=30.0, step=1.0)
        fare = st.number_input("票價（英鎊）", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
    with right:
        sibsp = st.number_input("同行兄弟姊妹／配偶人數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女人數", min_value=0, max_value=10, value=0, step=1)
        embarked = st.selectbox(
            "登船港口",
            options=["S", "C", "Q"],
            format_func={"S": "南安普敦（S）", "C": "瑟堡（C）", "Q": "皇后鎮（Q）"}.get,
        )
    submitted = st.form_submit_button("預測生存結果", type="primary", use_container_width=True)

if submitted:
    # 使用與訓練資料相同的欄位名稱，交由 Pipeline 自動執行轉換。
    passenger = pd.DataFrame(
        [
            {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
            }
        ]
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])
    if prediction == 1:
        st.success(f"預測結果：較可能生還（生還機率 {survival_probability:.1%}）")
    else:
        st.warning(f"預測結果：較可能未生還（生還機率 {survival_probability:.1%}）")

st.caption("此模型僅供資料科學學習與示範，預測結果不代表歷史個人的實際命運。")
