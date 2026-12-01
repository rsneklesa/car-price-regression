import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Прогноз цены автомобиля")

APP_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model_data():
    with (APP_DIR / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda_data(path, modified_at):
    return pd.read_csv(path)


model_data = load_model_data()

eda_path = APP_DIR / "eda_train.csv"
eda = load_eda_data(eda_path, eda_path.stat().st_mtime_ns)

st.title("Прогноз стоимости автомобиля")


# 1. Коэффициенты модели Ridge

st.header("Коэффициенты модели Ridge")

ridge = model_data["model"].named_steps["ridge"]

coefficients = pd.Series(
    ridge.coef_,
    index=model_data["model_columns"],
    name="Коэффициент",
)

n_features = st.slider(
    "Количество отображаемых признаков:",
    min_value=1,
    max_value=len(coefficients),
    value=min(10, len(coefficients)),
)

selected = coefficients.sort_values(key=abs).tail(n_features)
colors = ["#2563eb" if value >= 0 else "#d97706" for value in selected]

fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * n_features)))
ax.barh(selected.index, selected.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Коэффициент после стандартизации признаков")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)


# 2. Ввод характеристик и прогноз цены

st.header("Расчёт стоимости автомобиля")

encoder = model_data["encoder"]
cat_columns = model_data["cat_columns"]
categories = dict(zip(cat_columns, encoder.categories_))

category_labels = {
    "fuel": "Тип топлива",
    "seller_type": "Категория продавца",
    "transmission": "Тип коробки передач",
    "owner": "Категория владельца",
    "seats": "Количество мест",
}

max_km = int(eda["km_driven"].quantile(0.99))
max_km_text = f"{max_km:,}".replace(",", " ")

with st.form("car_price_form"):
    left, right = st.columns(2)

    with left:
        year = st.number_input(
            "Год выпуска",
            min_value=int(eda["year"].min()),
            max_value=int(eda["year"].max()),
            value=int(eda["year"].median()),
            step=1,
        )

        km_driven = st.number_input(
            "Пробег, км",
            min_value=0,
            max_value=max_km,
            value=int(eda["km_driven"].median()),
            step=1_000,
            help=(
                f"Максимальный пробег для расчёта — {max_km_text} км. "
                "Это 99-й процентиль тренировочной выборки."
            ),
        )

        mileage = st.number_input(
            "Топливная экономичность, км/л",
            min_value=0.0,
            max_value=float(eda["mileage"].max()),
            value=float(eda["mileage"].median()),
            step=0.1,
            format="%.2f",
        )

        engine = st.number_input(
            "Объём двигателя, см³",
            min_value=int(eda["engine"].min()),
            max_value=int(eda["engine"].max()),
            value=int(eda["engine"].median()),
            step=1,
        )

        max_power = st.number_input(
            "Мощность двигателя, bhp",
            min_value=0.0,
            max_value=float(eda["max_power"].max()),
            value=float(eda["max_power"].median()),
            step=1.0,
            format="%.2f",
        )

    with right:
        selected_categories = {}

        for col in cat_columns:
            options = categories[col].tolist()
            default_index = options.index(5) if col == "seats" and 5 in options else 0

            selected_categories[col] = st.selectbox(
                category_labels[col],
                options=options,
                index=default_index,
            )

    submitted = st.form_submit_button("Рассчитать цену")

if submitted:
    if mileage <= 0 or max_power <= 0:
        st.warning(
            "Для расчёта цены топливная экономичность и мощность двигателя "
            "должны быть больше нуля. Исправьте значение и повторите расчёт."
        )
    else:
        # Аггрегация характеристик одного автомобиля в строку таблицы.
        car = pd.DataFrame(
            [{
                "year": year,
                "km_driven": km_driven,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                **selected_categories,
            }],
            columns=model_data["input_columns"],
        )

        # Кодирование категорий аналогичным способом, что и при обучении.
        encoded = pd.DataFrame(
            encoder.transform(car[cat_columns]),
            columns=encoder.get_feature_names_out(cat_columns),
            index=car.index,
        )

        # Восстановление порядка признаков и рассчет цены.
        X_car = pd.concat([car.drop(columns=cat_columns), encoded], axis=1)
        X_car = X_car[model_data["model_columns"]]
        price = model_data["model"].predict(X_car)[0]

        if price <= 0:
            st.warning(
                "Для данного сочетания характеристик модель рассчитала цену "
                "меньше или равную нулю. Проверьте введённые значения."
            )
        else:
            price_text = f"{price:,.0f}".replace(",", " ")
            st.metric("Прогнозируемая цена продажи", price_text)


# 3. Разведочный анализ тренировочной выборки

st.header("EDA тренировочной выборки")

eda_labels = {
    "year": "Год выпуска",
    "selling_price": "Цена продажи",
    "km_driven": "Пробег, км",
    "mileage": "Топливная экономичность, км/л",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность двигателя, bhp",
    "seats": "Количество мест",
}

# Рассчет корреляций по тренировочной выборке.
corr = eda[list(eda_labels)].corr(method="pearson")


def show_scatter(x, y, title):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.scatter(eda[x], eda[y], s=12, alpha=0.25, color="#2563eb")
    ax.set_title(f"{title}  (r = {corr.loc[x, y]:.3f})")
    ax.set_xlabel(eda_labels[x])
    ax.set_ylabel(eda_labels[y])
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


price_tab, features_tab, heatmap_tab = st.tabs([
    "Связь признаков с ценой",
    "Связи между признаками",
    "Тепловая карта коэффициентов Пирсона",
])

with price_tab:
    show_scatter("max_power", "selling_price", "Цена vs Мощность двигателя")
    show_scatter("engine", "selling_price", "Цена vs Объём двигателя")
    show_scatter("year", "selling_price", "Цена vs Год выпуска")

with features_tab:
    show_scatter("engine", "max_power", "Объём vs Мощность двигателя")
    show_scatter("engine", "seats", "Объём двигателя vs Число мест")
    show_scatter("engine", "mileage", "Объём двигателя vs Топливная экономичность")

with heatmap_tab:
    fig, ax = plt.subplots(figsize=(8, 6))

    heatmap = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    positions = range(len(corr.columns))
    ax.set_xticks(positions, labels=corr.columns, rotation=45, ha="right")
    ax.set_yticks(positions, labels=corr.index)

    for row in range(len(corr.index)):
        for col in range(len(corr.columns)):
            value = corr.iloc[row, col]
            ax.text(
                col,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="white" if abs(value) >= 0.6 else "black",
            )

    ax.set_title("Корреляции Пирсона в тренировочной выборке")
    fig.colorbar(heatmap, ax=ax, label="Коэффициент Пирсона")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
