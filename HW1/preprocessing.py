"""Предобработка по заданиям 4–6, 20 и 24."""
import re
import numpy as np
import pandas as pd

RAW_COLUMNS = ['name', 'year', 'km_driven', 'fuel', 'seller_type',
               'transmission', 'owner', 'mileage', 'engine', 'max_power',
               'torque', 'seats']


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    value = str(value).lower().replace(',', '')
    match = re.match(r'\s*(\d+(?:\.\d+)?)', value)
    if match is None:
        return np.nan, np.nan
    torque = float(match.group(1))
    if re.search(r'kgf?\s*[-.]?\s*m', value):
        torque *= 9.80665
    elif not re.search(r'n\s*[-.]?\s*m', value):
        torque = np.nan
    parts = re.split(r'@|\bat\b', value, maxsplit=1)
    rpm = np.nan
    if len(parts) > 1:
        numbers = re.findall(r'\d+(?:\.\d+)?', parts[1])
        if numbers:
            rpm = max(map(float, numbers))
    return torque, rpm


def feature_engineering(X, full_names, generated=False, extracted=False,
                        transformed=False):
    X = X.copy()
    if generated:
        X['age'] = 2020 - X['year']
        X['age_squared'] = X['age'] ** 2
        engine_liters = X['engine'].clip(lower=1) / 1000
        X['power_per_liter'] = X['max_power'] / engine_liters
        X['torque_per_liter'] = X['torque'] / engine_liters
        X['km_per_year'] = X['km_driven'] / X['age'].clip(lower=1)
        X['power_squared'] = X['max_power'] ** 2
        X['power_age'] = X['max_power'] * X['age']
    if extracted:
        X['car_model'] = (full_names.str.strip().str.split()
                          .str[:2].str.join(' '))
        X['third_owner_or_more'] = X['owner'].isin([
            'Third Owner', 'Fourth & Above Owner']).astype(int)
        X['early_owner_dealer'] = (
            X['owner'].isin(['First Owner', 'Second Owner'])
            & X['seller_type'].isin(['Dealer', 'Trustmark Dealer'])
        ).astype(int)
        X['automatic_diesel'] = (
            (X['transmission'] == 'Automatic') & (X['fuel'] == 'Diesel')
        ).astype(int)
    if transformed:
        for col in ['km_driven', 'engine', 'max_power', 'torque']:
            X[col] = np.log1p(X[col].clip(lower=0))
    return X


def preprocess(df, medians, fe_params):
    missing = set(RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(sorted(missing)))
    if df.empty:
        raise ValueError('Нет строк для прогноза.')
    df = df[RAW_COLUMNS].copy()
    full_names = df['name'].copy()
    for col in ['name', 'fuel', 'seller_type', 'transmission', 'owner']:
        if df[col].isna().any() or df[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'Заполните категориальный признак {col}.')
    for col in ['year', 'km_driven', 'seats']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = (df[col].astype('string')
                   .str.extract(r'^\s*(\d+(?:\.\d+)?)', expand=False)
                   .astype(float))
    parsed = pd.DataFrame(df['torque'].apply(parse_torque).tolist(),
                          index=df.index, columns=['torque', 'max_torque_rpm'])
    df[['torque', 'max_torque_rpm']] = parsed
    df = df.fillna(medians)
    df[['engine', 'seats']] = df[['engine', 'seats']].astype(int)
    df['name'] = df['name'].str.strip().str.split().str[0]
    return feature_engineering(df, full_names, *fe_params)


def predict_prices(df, artifact):
    prepared = preprocess(df, artifact['medians'], artifact['fe_params'])
    return artifact['model'].predict(prepared[artifact['feature_columns']])
