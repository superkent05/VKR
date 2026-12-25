"""Консольное приложение: прогноз свойств композиционных материалов."""
from pathlib import Path

import joblib
import pandas as pd

MODELS_PATH = Path(__file__).with_name('models.joblib')


def ask_value(name, low, median, high):
    """Запрашивает число. Enter подставляет медиану."""
    while True:
        text = input(f'{name} [{low:.2f} ... {high:.2f}], Enter = {median:.2f}: ').strip()
        if not text:
            return median
        try:
            value = float(text.replace(',', '.'))
        except ValueError:
            print('  Нужно ввести число.')
            continue
        if low <= value <= high:
            return value
        print('  Значение вне диапазона обучающих данных, введите другое.')


def predict(item):
    values = {name: ask_value(name, *bounds) for name, bounds in item['features'].items()}
    result = item['model'].predict(pd.DataFrame([values]))[0]
    print(f"\nПрогноз. {item['title']}: {result:.3f}")


def main():
    models = joblib.load(MODELS_PATH)
    menu = {'1': 'modulus', '2': 'strength', '3': 'ratio'}
    while True:
        print('\nЧто прогнозировать?')
        for key, name in menu.items():
            print(f"  {key} - {models[name]['title']}")
        print('  0 - выход')
        choice = input('Ваш выбор: ').strip()
        if choice == '0':
            break
        if choice in menu:
            predict(models[menu[choice]])
        else:
            print('Нет такого пункта.')


if __name__ == '__main__':
    main()
