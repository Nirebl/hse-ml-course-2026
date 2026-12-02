import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import RAW_COLUMNS, predict_prices


def render_prediction(data, artifact):
    st.caption('Цена в денежных единицах датасета.')
    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV-файл'], horizontal=True)
    if mode == 'Один автомобиль':
        with st.form('single_car'):
            left, right = st.columns(2)
            with left:
                name = st.text_input('Название', 'Maruti Swift Dzire VDI')
                year = st.number_input('Год выпуска', 1900, 2020, 2014)
                km = st.number_input('Пробег, км', min_value=0, value=100000)
                fuel = st.selectbox('Топливо', sorted(data['fuel'].unique()))
                seller = st.selectbox('Тип продавца', sorted(data['seller_type'].unique()))
                owner = st.selectbox('Владелец', sorted(data['owner'].unique()))
            with right:
                transmission = st.selectbox('Коробка передач', sorted(data['transmission'].unique()))
                mileage = st.text_input('Экономичность (kmpl или km/kg)', '23.4 kmpl')
                engine = st.text_input('Объем двигателя (CC)', '1248 CC')
                power = st.text_input('Мощность (bhp)', '74 bhp')
                torque = st.text_input('Крутящий момент и обороты', '190Nm@ 2000rpm')
                seats = st.selectbox('Посадочные места', sorted(data['seats'].unique()))
            submitted = st.form_submit_button('Рассчитать стоимость')
        if submitted:
            row = dict(zip(RAW_COLUMNS, [name, year, km, fuel, seller,
                        transmission, owner, mileage or np.nan, engine or np.nan,
                        power or np.nan, torque or np.nan, seats]))
            try:
                price = float(predict_prices(pd.DataFrame([row]), artifact)[0])
                st.metric('Прогноз стоимости', f'{price:,.0f}'.replace(',', ' '))
                if price <= 0:
                    st.warning('Модель выдала неположительную цену. Такой прогноз непригоден для оценки.')
            except Exception as exc:
                st.error(f'Ошибка предобработки: {exc}')
    else:
        template = pd.DataFrame([['Maruti Swift Dzire VDI', 2014, 145500,
                    'Diesel', 'Individual', 'Manual', 'First Owner',
                    '23.4 kmpl', '1248 CC', '74 bhp', '190Nm@ 2000rpm', 5]],
                    columns=RAW_COLUMNS)
        st.download_button('Скачать пример CSV', template.to_csv(index=False).encode(),
                           'example.csv', 'text/csv')
        uploaded = st.file_uploader('CSV с исходными признаками', type=['csv'])
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                st.dataframe(raw.head())
                if st.button('Получить прогнозы'):
                    output = raw.copy()
                    output['predicted_price'] = predict_prices(raw, artifact)
                    st.dataframe(output)
                    if (output['predicted_price'] <= 0).any():
                        st.warning('Некоторые прогнозы неположительны.')
                    st.download_button('Скачать результаты', output.to_csv(index=False).encode(),
                                       'predictions.csv', 'text/csv')
            except Exception as exc:
                st.error(f'Не удалось обработать CSV: {exc}')
