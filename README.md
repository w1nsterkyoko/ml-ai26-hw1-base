# ДЗ 1 (Base): прогноз цены автомобиля

Решение [задания курса ML_AI26](https://github.com/Murcha1990/ML_AI26/blob/main/homeworks/base/HW1_Regression_with_inference_base.ipynb).

- [Ноутбук с выполненными ячейками](HW1_Regression_with_inference_base_completed.ipynb)
- [Выводы и оценка приложения](CONCLUSIONS.md)
- [Приложение Streamlit](https://ml-ai26-hw1-base.streamlit.app/)
- [Репозиторий с решением](https://github.com/w1nsterkyoko/ml-ai26-hw1-base)

В `cars_profile.html` лежит HTML-отчёт Sweetviz по данным. `car_price_model.pickle` — обученная модель, которую использует приложение. `cars_train.csv` и `cars_test.csv` нужны для повторного запуска ноутбука; тестовый CSV также можно загрузить в приложение.

## Локальный запуск

```bash
pip install -r requirements.txt
streamlit run app.py
```

Для запуска ноутбука откройте его в Jupyter или Colab и выполните ячейки сверху вниз. CSV-файлы должны лежать рядом с ноутбуком.
