import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


def render_eda(data):
    st.write(f'Обучающая выборка: {len(data)} автомобилей')
    numeric = data.select_dtypes(include='number').columns.tolist()
    column = st.selectbox('Распределение признака', numeric,
                          index=numeric.index('selling_price'))
    log_axis = st.checkbox('Логарифмическая ось X', value=False)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    values = data[column].dropna()
    if log_axis:
        values = values[values > 0]
    sns.histplot(values, bins=40, ax=ax, log_scale=log_axis)
    ax.set_xlabel(column)
    st.pyplot(fig)
    plt.close(fig)
    cat = st.selectbox('Сравнить цены по категории',
                       ['transmission', 'fuel', 'seller_type', 'owner', 'seats'])
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(data=data, x=cat, y='selling_price', ax=ax)
    ax.tick_params(axis='x', labelrotation=15)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(data[numeric].corr(), annot=True, fmt='.2f',
                cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    with st.expander('Описательные статистики'):
        st.dataframe(data.describe())
