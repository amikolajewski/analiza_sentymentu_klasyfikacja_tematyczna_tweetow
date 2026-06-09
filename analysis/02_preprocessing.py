import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from src.preprocessing.preprocess import preprocess_and_filter_english

# ścieżki projektu
project_root  = Path(__file__).parent.parent
sample_path   = project_root / "data" / "raw" / "sample_tweets_500k.parquet"
processed_dir = project_root / "data" / "processed"
figures_dir   = project_root / "results" / "figures"
tables_dir    = project_root / "results" / "tables"

for d in [processed_dir, figures_dir, tables_dir]:
    d.mkdir(parents=True, exist_ok=True)

# wczytanie próbki
print("Wczytywanie próbki 500k...", flush=True)
df = pd.read_parquet(sample_path)
print(f"Wczytano {len(df):,} rekordów | Kolumny: {df.columns.tolist()}")

# preprocessing i filtracja
df_en, lang_stats = preprocess_and_filter_english(df, text_column='tweet')

# =========================================================
# ZAPIS WYNIKÓW
# =========================================================

# pełna tabela rozkładu języków
lang_stats.to_csv(tables_dir / "02_language_distribution.csv", index=False)

# statystyki preprocessingu
n_original  = len(df)
n_after_en  = len(df_en)
n_too_short = len(df[df['tweet'].str.len() <= 15]) if 'tweet' in df.columns else 0

stats = pd.DataFrame({
    'metryka': [
        'rekordy_oryginalne',
        'po_filtracji_EN',
        'odrzucone_inne_jezyki',
        'retencja_EN_procent',
        'srednia_dlugosc_clean_text',
        'mediana_dlugosc_clean_text',
    ],
    'wartosc': [
        n_original,
        n_after_en,
        n_original - n_after_en,
        round(n_after_en / n_original * 100, 2),
        round(df_en['clean_text'].str.len().mean(), 2),
        round(df_en['clean_text'].str.len().median(), 2),
    ]
})
stats.to_csv(tables_dir / "02_preprocessing_stats.csv", index=False)
print("\nStatystyki preprocessingu:")
print(stats.to_string(index=False))

# =========================================================
# WYKRESY
# =========================================================

TOP_N = 15
top_langs = lang_stats.head(TOP_N)

# 1. Poziomy wykres słupkowy: top języki według liczby tweetów
fig, ax = plt.subplots(figsize=(11, 7))

colors = ['#2563eb' if lang == 'en' else '#94a3b8'
          for lang in top_langs['language']]

bars = ax.barh(top_langs['language'][::-1],
               top_langs['count'][::-1],
               color=colors[::-1], edgecolor='white', linewidth=0.5)

# etykiety z wartościami
for bar, val in zip(bars, top_langs['count'][::-1]):
    ax.text(bar.get_width() + n_original * 0.002, bar.get_y() + bar.get_height() / 2,
            f'{val:,}', va='center', fontsize=9, color='#1e293b')

ax.set_xlabel("Liczba tweetów", fontsize=11)
ax.set_title(f"Rozkład języków w próbce — top {TOP_N}\n"
             f"(niebieski = EN, szary = pozostałe)",
             fontsize=13, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "02_language_distribution_bar.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 02_language_distribution_bar.png")

# 2. Wykres kołowy: EN vs pozostałe
n_other = n_original - n_after_en
fig, ax = plt.subplots(figsize=(7, 7))
wedges, texts, autotexts = ax.pie(
    [n_after_en, n_other],
    labels=['Angielski (EN)', 'Pozostałe języki'],
    autopct='%1.1f%%',
    colors=['#2563eb', '#e2e8f0'],
    startangle=90,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
for t in autotexts:
    t.set_fontsize(12)
    t.set_fontweight('bold')
ax.set_title("Udział języka angielskiego w próbce",
             fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(figures_dir / "02_language_pie.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 02_language_pie.png")

# 3. Histogram długości clean_text po filtracji
fig, ax = plt.subplots(figsize=(11, 6))
lengths = df_en['clean_text'].str.len()
ax.hist(lengths, bins=60, color='#2563eb', alpha=0.85, edgecolor='white')
ax.axvline(lengths.mean(),   color='#dc2626', linewidth=1.8,
           linestyle='--', label=f'Średnia: {lengths.mean():.0f} zn.')
ax.axvline(lengths.median(), color='#f97316', linewidth=1.8,
           linestyle=':',  label=f'Mediana: {lengths.median():.0f} zn.')
ax.set_xlabel("Długość clean_text [znaki]", fontsize=11)
ax.set_ylabel("Liczba tweetów", fontsize=11)
ax.set_title("Rozkład długości przetworzonych tweetów (EN)",
             fontsize=13, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.legend(fontsize=10)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "02_clean_text_length_dist.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 02_clean_text_length_dist.png")

# zapis przetworzonego zbioru
output_path = processed_dir / "sample_tweets_500k_en.parquet"
df_en.to_parquet(output_path, index=False, compression='snappy')

print(f"\nPrzetworzony zbiór zapisany: {output_path}")
print("Krok 2 (Filtracja + Preprocessing) zakończony.")