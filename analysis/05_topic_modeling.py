import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import joblib
from pathlib import Path
from bertopic import BERTopic
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer

project_root = Path(__file__).parent.parent
input_path   = project_root / "data" / "processed" / "sample_tweets_500k_en.parquet"
output_path  = project_root / "data" / "processed" / "sample_tweets_500k_en_topics.parquet"
figures_dir  = project_root / "results" / "figures"
tables_dir   = project_root / "results" / "tables"
models_dir   = project_root / "models"

for d in [figures_dir, tables_dir, models_dir]:
    d.mkdir(parents=True, exist_ok=True)

# wczytanie przetworzonego zbioru anglojęzycznych tweetów
print("Wczytywanie danych...", flush=True)
df = pd.read_parquet(input_path)
df = df[df['clean_text'].str.strip().str.len() > 0].reset_index(drop=True)
print(f"Wczytano {len(df):,} rekordów")

# =========================================================
# 1. BERTopic
# =========================================================
print("\n=== BERTopic ===", flush=True)
print(f"Trening na całym zbiorze {len(df):,} rekordów.", flush=True)

# konfiguracja redukcji wymiarowości – UMAP redukuje przestrzeń embeddingów
# przed klastrowaniem, co przyspiesza HDBSCAN i poprawia jakość klastrów
umap_model = UMAP(
    n_neighbors=15, n_components=5,
    min_dist=0.0, metric='cosine', random_state=42
)

# konfiguracja algorytmu klastrowania – HDBSCAN grupuje podobne embeddingi
# min_cluster_size=50 oznacza że temat musi zawierać co najmniej 50 dokumentów
hdbscan_model = HDBSCAN(
    min_cluster_size=50, metric='euclidean',
    cluster_selection_method='eom', prediction_data=True
)

# wektoryzator do ekstrakcji słów kluczowych per temat metodą c-TF-IDF
vectorizer_model = CountVectorizer(
    stop_words="english", ngram_range=(1, 2), min_df=5
)

# model embeddingów – zamienia tweety na wektory semantyczne 384-wymiarowe
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# inicjalizacja BERTopic z ograniczeniem do 80 tematów po scaleniu
bertopic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    vectorizer_model=vectorizer_model,
    nr_topics=80,
    verbose=True
)

# trening i przypisanie tematów do każdego tweeta
bertopic_topics, _ = bertopic_model.fit_transform(df['clean_text'].tolist())
df['bertopic_topic'] = bertopic_topics

bertopic_info = bertopic_model.get_topic_info()
n_topics = len(bertopic_info[bertopic_info['Topic'] != -1])
print(f"Liczba wykrytych tematów: {n_topics}")

# zapis tabeli z informacjami o tematach
bertopic_info.to_csv(tables_dir / "05_bertopic_topic_info.csv", index=False)

# zapis wytrenowanego modelu BERTopic
bertopic_model.save(str(models_dir / "bertopic_model"))
print("Zapisano: bertopic_model/")

# zapis modelu embeddingów – wymagany do klasyfikacji nowych dokumentów
embedding_model.save(str(models_dir / "sentence_transformer"))
print("Zapisano: sentence_transformer/")

# interaktywna wizualizacja przestrzeni tematycznej w formacie HTML
fig_interactive = bertopic_model.visualize_topics()
fig_interactive.write_html(str(figures_dir / "05_bertopic_interactive.html"))
print("Zapisano: 05_bertopic_interactive.html")

# wykres słupkowy top 15 tematów według liczby przypisanych dokumentów
top_bertopic = bertopic_info[bertopic_info['Topic'] != -1].head(15).copy()

fig, ax = plt.subplots(figsize=(12, 8))
ax.barh(top_bertopic['Name'], top_bertopic['Count'],
        color='#3b82f6', edgecolor='white')
ax.set_xlabel("Liczba tweetów", fontsize=12)
ax.set_title(f"Top 15 tematów – BERTopic (łącznie {n_topics} tematów)",
             fontsize=14, fontweight='bold')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "05_bertopic_top_topics.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 05_bertopic_top_topics.png")

# =========================================================
# 2. LDA (baseline)
# =========================================================
print("\n=== LDA (baseline) ===", flush=True)

N_TOPICS_LDA = 80

# wektoryzacja Bag-of-Words – LDA operuje na macierzy częstości słów,
# nie na embeddingach semantycznych jak BERTopic
vectorizer_lda = CountVectorizer(
    max_df=0.95, min_df=5,
    stop_words='english', ngram_range=(1, 2)
)
dtm = vectorizer_lda.fit_transform(df['clean_text'])

# trening modelu LDA metodą online – przetwarza dane w batchach,
# co zmniejsza zużycie pamięci RAM przy dużych zbiorach
lda_model = LatentDirichletAllocation(
    n_components=N_TOPICS_LDA,
    random_state=42,
    max_iter=10,
    learning_method='online',
    n_jobs=1,
    verbose=1
)
lda_model.fit(dtm)

# zapis modelu i wektoryzatora – oba są wymagane do późniejszej klasyfikacji
joblib.dump(lda_model,      models_dir / "lda_model.pkl")
joblib.dump(vectorizer_lda, models_dir / "lda_vectorizer.pkl")
print("Zapisano: lda_model.pkl + lda_vectorizer.pkl")

feature_names = vectorizer_lda.get_feature_names_out()

# ekstrakcja top 10 słów dla każdego tematu LDA
lda_topic_words = []
for topic_idx, topic in enumerate(lda_model.components_):
    top_words = [feature_names[i] for i in topic.argsort()[:-11:-1]]
    lda_topic_words.append({
        'topic_id': topic_idx,
        'top_words': ', '.join(top_words)
    })
lda_df = pd.DataFrame(lda_topic_words)
lda_df.to_csv(tables_dir / "05_lda_topic_words.csv", index=False)
print("Zapisano: 05_lda_topic_words.csv")

# budowa macierzy wag słów per temat – znormalizowane wagi
# pokazują relatywne znaczenie słowa w kontekście danego tematu
TOP_WORDS = 10
lda_matrix = np.zeros((N_TOPICS_LDA, TOP_WORDS))
top_words_per_topic = []

for topic_idx, topic in enumerate(lda_model.components_):
    top_idx = topic.argsort()[:-TOP_WORDS - 1:-1]
    top_words_per_topic.append([feature_names[i] for i in top_idx])
    lda_matrix[topic_idx] = topic[top_idx] / topic[top_idx].sum()

# heatmapa rozkładu wag słów – wizualizacja struktury wszystkich 80 tematów
fig, ax = plt.subplots(figsize=(14, 10))
im = ax.imshow(lda_matrix, aspect='auto', cmap='YlOrRd')
plt.colorbar(im, ax=ax, label='Znormalizowana waga słowa')
ax.set_xticks(range(TOP_WORDS))
ax.set_yticks(range(N_TOPICS_LDA))
ax.set_yticklabels([f"Temat {i}" for i in range(N_TOPICS_LDA)], fontsize=9)
ax.set_xticklabels([top_words_per_topic[0][i] for i in range(TOP_WORDS)],
                   rotation=30, ha='right', fontsize=9)
ax.set_title("Heatmapa wag słów – LDA (top 10 słów per temat)",
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(figures_dir / "05_lda_heatmap.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 05_lda_heatmap.png")

# wykres słupkowy top słów dla 6 przykładowych tematów LDA
N_SHOW = 6
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for i in range(N_SHOW):
    topic   = lda_model.components_[i]
    top_idx = topic.argsort()[:-11:-1]
    words   = [feature_names[j] for j in top_idx]
    weights = topic[top_idx] / topic[top_idx].sum()

    axes[i].barh(words[::-1], weights[::-1], color='#8b5cf6', edgecolor='white')
    axes[i].set_title(f"Temat {i}", fontsize=11, fontweight='bold')
    axes[i].spines[['top', 'right']].set_visible(False)
    axes[i].set_xlabel("Waga", fontsize=9)

plt.suptitle("Top słowa dla wybranych tematów LDA", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(figures_dir / "05_lda_top_words.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 05_lda_top_words.png")

# =========================================================
# PORÓWNANIE MODELI
# =========================================================
comparison = pd.DataFrame({
    'Model':            ['BERTopic', 'LDA'],
    'Liczba_tematow':   [n_topics,   N_TOPICS_LDA],
    'Metoda':           ['Embedding + Clustering', 'Probabilistic (Bag-of-Words)'],
    'Zbior_treningowy': [f'{len(df):,}', f'{len(df):,}']
})
comparison.to_csv(tables_dir / "05_topic_model_comparison.csv", index=False)

print("\n=== Porównanie modeli ===")
print(comparison.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(comparison['Model'], comparison['Liczba_tematow'],
              color=['#3b82f6', '#8b5cf6'], edgecolor='white', width=0.5)

for bar, val in zip(bars, comparison['Liczba_tematow']):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            str(val), ha='center', va='bottom', fontsize=13, fontweight='bold')

ax.set_ylabel("Liczba wykrytych tematów", fontsize=12)
ax.set_title("Porównanie modeli tematycznych", fontsize=14, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "05_topic_model_comparison.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 05_topic_model_comparison.png")

# zapis zbioru z przypisanymi tematami do nowego pliku
df.to_parquet(output_path, index=False, compression='snappy')
print(f"\nZapisano zbiór z tematami: {output_path}")
print("Krok 5 (Klasyfikacja tematyczna) zakończony.")