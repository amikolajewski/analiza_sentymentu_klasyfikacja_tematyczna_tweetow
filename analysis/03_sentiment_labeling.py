import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from transformers import pipeline
import torch

# =========================================================
# ŚCIEŻKI
# =========================================================
project_root = Path(__file__).parent.parent
input_path   = project_root / "data" / "processed" / "sample_tweets_500k_en.parquet"
output_path  = project_root / "data" / "processed" / "sample_tweets_500k_en_labeled.parquet"

figures_dir = project_root / "results" / "figures"
tables_dir  = project_root / "results" / "tables"

for d in [figures_dir, tables_dir]:
    d.mkdir(parents=True, exist_ok=True)

# =========================================================
# WCZYTANIE DANYCH
# =========================================================
print("Wczytywanie przetworzonego zbioru angielskiego...")
df = pd.read_parquet(input_path)
print(f"Wczytano {len(df):,} rekordów")

# =========================================================
# GENEROWANIE ETYKIET SENTYMENTU
# =========================================================
print("Ładowanie modelu sentymentu (cardiffnlp/twitter-roberta-base-sentiment-latest)...")
device = 0 if torch.cuda.is_available() else -1

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    device=device,
    batch_size=32
)

print("Generowanie etykiet sentymentu...")
texts = df['clean_text'].tolist()
results = sentiment_pipeline(texts, truncation=True, max_length=128)

df['sentiment_label'] = [res['label'] for res in results]
df['sentiment_score'] = [res['score'] for res in results]

# =========================================================
# STATYSTYKI I TABELA
# =========================================================
label_dist = df['sentiment_label'].value_counts().reset_index()
label_dist.columns = ['sentiment_label', 'count']
label_dist['percent'] = (label_dist['count'] / len(df) * 100).round(2)

print("\nRozkład etykiet sentymentu:")
print(label_dist.to_string(index=False))

# Zapis tabeli
label_dist.to_csv(tables_dir / "03_sentiment_label_distribution.csv", index=False)

# =========================================================
# WYKRESY
# =========================================================

# 1. Wykres kołowy rozkładu sentymentu
fig, ax = plt.subplots(figsize=(8, 8))
colors = {'positive': '#22c55e', 'neutral': '#eab308', 'negative': '#ef4444'}
pie_colors = [colors.get(label, '#64748b') for label in label_dist['sentiment_label']]

wedges, texts, autotexts = ax.pie(
    label_dist['count'],
    labels=label_dist['sentiment_label'],
    autopct='%1.1f%%',
    colors=pie_colors,
    startangle=90,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2}
)
for t in autotexts:
    t.set_fontsize(13)
    t.set_fontweight('bold')
ax.set_title("Rozkład sentymentu w zbiorze angielskim\n(n=500k)",
             fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(figures_dir / "03_sentiment_pie.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 03_sentiment_pie.png")

# 2. Wykres słupkowy rozkładu sentymentu
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.bar(label_dist['sentiment_label'], label_dist['count'],
              color=pie_colors, edgecolor='white', linewidth=1.5)

for bar, count, pct in zip(bars, label_dist['count'], label_dist['percent']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2000,
            f'{count:,}\n({pct}%)', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel("Liczba tweetów", fontsize=12)
ax.set_title("Rozkład sentymentu (Positive / Neutral / Negative)", fontsize=14, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "03_sentiment_bar.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 03_sentiment_bar.png")

# 3. Histogram confidence score
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(df['sentiment_score'], bins=50, color='#3b82f6', alpha=0.85, edgecolor='white')
ax.axvline(df['sentiment_score'].mean(), color='#ef4444', linewidth=2,
           linestyle='--', label=f'Średnia: {df["sentiment_score"].mean():.3f}')
ax.set_xlabel("Prawdopodobieństwo predykcji (confidence)", fontsize=12)
ax.set_ylabel("Liczba tweetów", fontsize=12)
ax.set_title("Rozkład pewności modelu sentymentu", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "03_sentiment_confidence_hist.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 03_sentiment_confidence_hist.png")

# =========================================================
# ZAPIS ZBIORU Z ETYKIETAMI
# =========================================================
df.to_parquet(output_path, index=False, compression='snappy')
print(f"\nZapisano zbiór z etykietami: {output_path}")

print("\nKrok 3 (Pseudo-labeling sentymentu) zakończony.")