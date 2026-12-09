from pathlib import Path

import ray
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ray.data.aggregate import Count

DATA_PATH = "data/raw/chicago_2024_sample.csv"
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

ray.init()

# Wczytanie danych
ds = ray.data.read_csv(DATA_PATH)

print("Liczba rekordów:", ds.count())
print("Struktura danych:")
print(ds.schema())

# ANALIZA 1: Najczęstsze rodzaje przestępstw
types = (
    ds.groupby("primary_type")
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .sort_values("liczba", ascending=False)
    .head(10)
)

types.to_csv(
    RESULTS / "top10_crimes_2024.csv",
    index=False
)

print("\nTOP 10 rodzajów przestępstw:")
print(types.to_string(index=False))

plt.figure(figsize=(10, 5))
plt.barh(types["primary_type"][::-1], types["liczba"][::-1])
plt.title("Najczęstsze rodzaje przestępstw")
plt.xlabel("Liczba zdarzeń")
plt.tight_layout()
plt.savefig(RESULTS / "crime_types.png", dpi=150)
plt.close()

# ANALIZA 2: Obszary miasta
areas = (
    ds.groupby("community_area")
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["community_area"])
    .sort_values("liczba", ascending=False)
    .head(10)
)

areas["community_area"] = areas["community_area"].astype(int)

areas.to_csv(
    RESULTS / "top10_areas_2024.csv",
    index=False
)

print("\nTOP 10 obszarów miasta:")
print(areas.to_string(index=False))

# ANALIZA 3: Godziny zdarzeń
def add_calendar_fields(batch):
    batch = batch.copy()
    dates = pd.to_datetime(batch["date"], errors="coerce")
    batch["hour"] = dates.dt.hour
    batch["month"] = dates.dt.month
    batch["weekday"] = dates.dt.dayofweek
    return batch

ds_calendar = ds.map_batches(
    add_calendar_fields,
    batch_format="pandas"
)

hours = (
    ds_calendar.groupby("hour")
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["hour"])
    .sort_values("hour")
)

hours["hour"] = hours["hour"].astype(int)

hours.to_csv(
    RESULTS / "crimes_by_hour_2024.csv",
    index=False
)

print("\nLiczba zdarzeń według godziny:")
print(hours.to_string(index=False))

plt.figure(figsize=(9, 5))
plt.plot(hours["hour"], hours["liczba"], marker="o")
plt.title("Liczba przestępstw według godziny")
plt.xlabel("Godzina")
plt.ylabel("Liczba zdarzeń")
plt.xticks(range(0, 24, 2))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "crimes_by_hour.png", dpi=150)
plt.close()

# ANALIZA 4: Zdarzenia według miesiąca
monthly = (
    ds_calendar.groupby("month")
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["month"])
    .sort_values("month")
)

monthly["month"] = monthly["month"].astype(int)
monthly.to_csv(RESULTS / "crimes_by_month_2024.csv", index=False)

plt.figure(figsize=(9, 5))
plt.plot(monthly["month"], monthly["liczba"], marker="o")
plt.title("Liczba zdarzeń według miesiąca")
plt.xlabel("Miesiąc")
plt.ylabel("Liczba zdarzeń")
plt.xticks(range(1, 13))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "crimes_by_month_2024.png", dpi=150)
plt.close()

# ANALIZA 5: Zdarzenia według dnia tygodnia
weekday_names = [
    "Poniedziałek",
    "Wtorek",
    "Środa",
    "Czwartek",
    "Piątek",
    "Sobota",
    "Niedziela",
]
weekdays = (
    ds_calendar.groupby("weekday")
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["weekday"])
    .sort_values("weekday")
)

weekdays["weekday"] = weekdays["weekday"].astype(int)
weekdays["dzien_tygodnia"] = weekdays["weekday"].map(
    dict(enumerate(weekday_names))
)
weekdays.to_csv(RESULTS / "crimes_by_weekday_2024.csv", index=False)

plt.figure(figsize=(9, 5))
plt.bar(weekdays["dzien_tygodnia"], weekdays["liczba"])
plt.title("Liczba zdarzeń według dnia tygodnia")
plt.xlabel("Dzień tygodnia")
plt.ylabel("Liczba zdarzeń")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(RESULTS / "crimes_by_weekday_2024.png", dpi=150)
plt.close()

# ANALIZA 6: Rozkład zdarzeń według dnia tygodnia i godziny
weekday_hours = (
    ds_calendar.groupby(["weekday", "hour"])
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["weekday", "hour"])
)
weekday_hour_matrix = (
    weekday_hours.pivot(
        index="weekday",
        columns="hour",
        values="liczba",
    )
    .reindex(index=range(7), columns=range(24), fill_value=0)
    .fillna(0)
    .astype(int)
)
weekday_hour_matrix.to_csv(RESULTS / "crimes_by_weekday_and_hour_2024.csv")

plt.figure(figsize=(12, 5))
image = plt.imshow(
    weekday_hour_matrix,
    aspect="auto",
    cmap="YlOrRd",
    interpolation="nearest",
)
plt.colorbar(image, label="Liczba zdarzeń")
plt.title("Zdarzenia według dnia tygodnia i godziny")
plt.xlabel("Godzina")
plt.ylabel("Dzień tygodnia")
plt.xticks(range(0, 24, 2))
plt.yticks(range(7), weekday_names)
plt.tight_layout()
plt.savefig(RESULTS / "crimes_by_weekday_and_hour_2024.png", dpi=150)
plt.close()

# ANALIZA 7: Miesięczna liczba zdarzeń dla 5 najczęstszych rodzajów
top_types = (
    types["primary_type"]
    .head(5)
    .tolist()
)
top_types_monthly = (
    ds_calendar.groupby(["primary_type", "month"])
    .aggregate(Count(alias_name="liczba"))
    .to_pandas()
    .dropna(subset=["month"])
)
top_types_monthly = top_types_monthly[
    top_types_monthly["primary_type"].isin(top_types)
].copy()
top_types_monthly["month"] = top_types_monthly["month"].astype(int)
top_types_monthly.to_csv(
    RESULTS / "top5_crime_types_by_month_2024.csv",
    index=False,
)

type_month_matrix = (
    top_types_monthly.pivot(
        index="month",
        columns="primary_type",
        values="liczba",
    )
    .reindex(index=range(1, 13), columns=top_types, fill_value=0)
    .fillna(0)
    .astype(int)
)

plt.figure(figsize=(10, 5))
for crime_type in top_types:
    plt.plot(
        type_month_matrix.index,
        type_month_matrix[crime_type],
        marker="o",
        label=crime_type,
    )
plt.title("Miesięczna liczba zdarzeń dla 5 najczęstszych rodzajów")
plt.xlabel("Miesiąc")
plt.ylabel("Liczba zdarzeń")
plt.xticks(range(1, 13))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS / "top5_crime_types_by_month_2024.png", dpi=150)
plt.close()

print("\nWszystkie wyniki zapisano w folderze results.")

ray.shutdown()