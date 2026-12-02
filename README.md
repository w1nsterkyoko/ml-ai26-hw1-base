# дз 1, base, прогноз цены автомобиля

решение [задания курса ml_ai26](https://github.com/Murcha1990/ML_AI26/blob/main/homeworks/base/HW1_Regression_with_inference_base.ipynb)

- [ноутбук с выполненными ячейками](HW1_Regression_with_inference_base_completed.ipynb)
- [выводы и оценка приложения](CONCLUSIONS.md)
- [приложение streamlit](https://ml-ai26-hw1-base.streamlit.app/)
- [репозиторий с решением](https://github.com/w1nsterkyoko/ml-ai26-hw1-base)

`cars_profile.html` - html-отчёт по данным, `car_price_model.pickle` - обученная модель для приложения, `cars_train.csv` и `cars_test.csv` нужны для повторного запуска ноутбука, тестовый csv можно также загрузить в приложение

## как запустить локально

```bash
pip install -r requirements.txt
streamlit run app.py
```

ноутбук можно открыть в jupyter или colab и выполнить сверху вниз, csv-файлы должны лежать рядом с ним
