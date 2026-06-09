import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
from pathlib import Path

# konfiguracja sciezek
project_root = Path(__file__).parent.parent
sample_path = project_root / "data" / "raw" / "sample_tweets_500k.parquet"
results_dir = project_root / "results"
figures_dir = results_dir / "figures"
tables_dir = results_dir / "tables"

os.makedirs(figures_dir, exist_ok=True)
os.makedirs(tables_dir, exist_ok=True)

# wczytanie probki
df = pd.read_parquet(sample_path)

# ustawienie pelnego wyswietlania tekstu
pd.set_option('display.max_colwidth', None)
pd.set_option('display.max_rows', 20)

print(f"liczba rekordow: {df.shape[0]:,}")
print(f"liczba kolumn: {df.shape[1]}")
print(f"nazwy kolumn: {df.columns.tolist()}\n")

# pelny podglad przykladow
print("przykladowe tweety:")
print(df.head(8)[['tweet', 'date']])

# analiza dlugosci tekstu
col_text = 'tweet'

df['text_length'] = df[col_text].astype(str).str.len()

print("\nstatystyki dlugosci tweetow:")
print(df['text_length'].describe())

# zapis podsumowania
summary = pd.DataFrame({
    'metryka': ['liczba_tweetow', 'srednia_dlugosc', 'max_dlugosc', 'min_dlugosc'],
    'wartosc': [len(df), round(df['text_length'].mean(), 2),
                df['text_length'].max(), df['text_length'].min()]
})
summary.to_csv(tables_dir / "01_podsumowanie_podstawowe.csv", index=False)

# word cloud
print("\ngenerowanie word cloud...")
sample_text = " ".join(df[col_text].astype(str).sample(10000, random_state=42))

wordcloud = WordCloud(width=1000, height=600, background_color='white',
                     max_words=250).generate(sample_text)

plt.figure(figsize=(14, 7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("chmura slow - analiza tweetow")
plt.savefig(figures_dir / "01_wordcloud.png", dpi=300, bbox_inches='tight')
plt.show()

# rozklad dlugosci
plt.figure(figsize=(11, 6))
sns.histplot(df['text_length'], bins=80, kde=True, color='royalblue')
plt.title("rozklad dlugosci tweetow")
plt.xlabel("liczba znakow")
plt.ylabel("liczba tweetow")
plt.savefig(figures_dir / "01_rozklad_dlugosci.png", dpi=300, bbox_inches='tight')
plt.show()

print("\neksploracja zakonczona. wyniki zapisane w results/")