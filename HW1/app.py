from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

from views.eda import render_eda
from views.prediction import render_prediction
from views.model_analysis import render_model_analysis

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Прогноз стоимости автомобилей', layout='wide')
st.title('Прогноз стоимости автомобилей')


@st.cache_resource
def load_model():
    with (ROOT / 'model.pickle').open('rb') as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'assets/train_processed.csv')


try:
    artifact = load_model()
    data = load_data()
except Exception as exc:
    st.error(f'Не удалось загрузить артефакты. Выполните экспорт из ноутбука: {exc}')
    st.stop()

st.caption(f"Модель: {artifact['model_name']} (Ridge)")
metrics = artifact['metrics']
a, b, c = st.columns(3)
a.metric('CV R²', f"{metrics['cv_r2']:.3f}")
b.metric('Test R²', f"{metrics['test_r2']:.3f}")
c.metric('Прогнозы в пределах ±10%', f"{metrics['business_metric']:.1%}")
eda, inference, analysis = st.tabs(['Исследование данных', 'Прогноз цены', 'Анализ модели'])

with eda:
    render_eda(data)

with inference:
    render_prediction(data, artifact)

with analysis:
    render_model_analysis(artifact, ROOT)
