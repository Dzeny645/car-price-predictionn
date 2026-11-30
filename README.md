# Predikcija cijene polovnih automobila (`priceUSD`)

Regresioni projekat mašinskog učenja za procjenu tržišne cijene polovnog automobila u dolarima (`priceUSD`) na osnovu njegovih karakteristika.

## Struktura projekta
- `data/cars.csv` – ulazni skup podataka o automobilima
- `notebooks/01_eda.ipynb` – istraživačka analiza podataka (EDA)
- `src/data_cleaning.py` – čišćenje naziva kolona, uklanjanje nevalidnih/ekstremnih vrijednosti i standardizacija kategorija
- `src/feature_engineering.py` – kreiranje novih karakteristika (`car_age`, `mileage_per_year`, `engine_volume_liters`, `is_newer_car`, `is_high_mileage`, `brand_model`)
- `src/data_preprocessing.py` – definisanje ulaznih kolona i `ColumnTransformer` pipeline-a (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`)
- `src/model_training.py` – treniranje regresionog modela i čuvanje u `models/car_price_model.joblib`
- `src/model_evaluation.py` – računanje metrika (`MAE`, `MSE`, `RMSE`, `R2`) i prikaz primjera stvarnih vs. predviđenih cijena
- `src/model_comparison.py` – poređenje više regresionih algoritama na istom trening/test splitu
- `models/car_price_model.joblib` – sačuvani trenirani model
- `requirements.txt` – potrebne Python biblioteke

## Pokretanje projekta

1. Instaliraj biblioteke:
```bash
pip install -r requirements.txt