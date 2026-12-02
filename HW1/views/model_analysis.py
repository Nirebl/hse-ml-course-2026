import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


def render_model_analysis(artifact, root):
    pipeline = artifact['model']
    transformer = pipeline.named_steps['columntransformer']
    names = transformer.get_feature_names_out()
    weights = pd.Series(np.ravel(pipeline.named_steps['ridge'].coef_), index=names)
    k = st.slider('Количество отображаемых коэффициентов', 1, len(weights), min(20, len(weights)))
    largest = weights.loc[weights.abs().nlargest(k).index].sort_values()
    fig, ax = plt.subplots(figsize=(9, max(4, k * .3)))
    largest.plot.barh(ax=ax)
    ax.axvline(0, color='black', linewidth=.8)
    ax.set_xlabel('Коэффициент регрессии')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(weights.rename('Coefficient').to_frame())
    st.write('Свободный коэффициент:', float(pipeline.named_steps['ridge'].intercept_))
    path = root / 'assets/model_metrics.csv'
    if path.exists():
        st.subheader('Сравнение моделей на тестовой выборке')
        st.dataframe(pd.read_csv(path, index_col=0))
    path = root / 'assets/feature_engineering_metrics.csv'
    if path.exists():
        st.subheader('Эксперименты Feature Engineering')
        st.dataframe(pd.read_csv(path, index_col=0))
