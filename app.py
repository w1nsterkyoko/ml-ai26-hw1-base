import pickle
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title='Прогноз цены автомобиля', layout='wide')
st.title('Прогноз цены автомобиля')

with open('car_price_model.pickle', 'rb') as file:
    bundle = pickle.load(file)

def prepare(frame):
    frame = frame.copy()
    missing = set(bundle['required_columns']) - set(frame.columns)
    if missing:
        raise ValueError('Не хватает столбцов: ' + ', '.join(sorted(missing)))
    frame = frame[bundle['required_columns']]
    for col in ('mileage', 'engine', 'max_power'):
        frame[col] = pd.to_numeric(frame[col].astype('string').str.extract(r'([-+]?\d*\.?\d+)')[0], errors='coerce')
    for col, value in bundle['medians'].items():
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors='coerce').fillna(value)
    for col in set(bundle['categorical_features']) - {'seats'}:
        frame[col] = frame[col].astype(str)
    cont = pd.DataFrame(bundle['scaler'].transform(frame[bundle['continuous_features']]), columns=bundle['continuous_features'], index=frame.index)
    cat = pd.DataFrame(bundle['encoder'].transform(frame[bundle['categorical_features']]), columns=bundle['encoded_names'], index=frame.index)
    return pd.concat([cont, cat], axis=1)

tab1, tab2, tab3 = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])
with tab1:
    st.write('Загрузите CSV с теми же столбцами признаков, что и в обучающем наборе. Столбцы `selling_price` и `torque` необязательны.')
    uploaded = st.file_uploader('CSV с автомобилями', type='csv')
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
            prediction = bundle['model'].predict(prepare(incoming))
            result = incoming.copy()
            result['predicted_price'] = prediction
            st.dataframe(result.head(50))
            st.download_button('Скачать прогнозы', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
        except Exception as exc:
            st.error(f'Не удалось обработать файл: {exc}')
with tab2:
    train = bundle['training_data']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(train['selling_price'], bins=35, ax=axes[0])
    axes[0].set_title('Распределение цен')
    sns.scatterplot(data=train.sample(min(1500, len(train)), random_state=42), x='year', y='selling_price', alpha=.35, ax=axes[1])
    axes[1].set_title('Цена и год выпуска')
    st.pyplot(fig)
with tab3:
    coef = pd.Series(bundle['model'].coef_, index=bundle['model'].feature_names_in_).sort_values(key=abs)
    st.bar_chart(coef)
    st.caption('Числовые признаки стандартизованы; категориальные представлены индикаторами.')
