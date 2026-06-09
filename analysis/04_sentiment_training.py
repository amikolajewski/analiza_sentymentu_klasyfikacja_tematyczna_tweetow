import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import torch
import warnings
warnings.filterwarnings('ignore')

project_root = Path(__file__).parent.parent
input_path   = project_root / "data" / "processed" / "sample_tweets_500k_en_labeled.parquet"
tables_dir   = project_root / "results" / "tables"
figures_dir  = project_root / "results" / "figures"
models_dir   = project_root / "models"

for d in [tables_dir, figures_dir, models_dir]:
    d.mkdir(parents=True, exist_ok=True)

# mapowanie etykiet tekstowych na numeryczne – wymagane przez XGBoost i transformery
label_map    = {'negative': 0, 'neutral': 1, 'positive': 2}
label_names  = ['negative', 'neutral', 'positive']
label_colors = {'negative': '#ef4444', 'neutral': '#eab308', 'positive': '#22c55e'}

# =========================================================
# FUNKCJE POMOCNICZE
# =========================================================

def plot_confusion_matrix(y_true, y_pred, title, filename):
    # macierz pomyłek z wartościami bezwzględnymi i procentowymi per wiersz
    cm     = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_pct, cmap='Blues')
    plt.colorbar(im, ax=ax, format='%.0f%%')

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(label_names, fontsize=11)
    ax.set_yticklabels(label_names, fontsize=11)
    ax.set_xlabel("Predykcja", fontsize=12)
    ax.set_ylabel("Rzeczywista etykieta", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)',
                    ha='center', va='center', fontsize=10,
                    color='white' if cm_pct[i, j] > 50 else '#1e293b')

    plt.tight_layout()
    plt.savefig(figures_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano: {filename}")


def plot_class_f1(report_dict, title, filename):
    # wykres słupkowy F1-score dla każdej klasy sentymentu
    f1_scores = [report_dict[label]['f1-score'] for label in label_names]
    colors    = [label_colors[label] for label in label_names]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(label_names, f1_scores, color=colors, edgecolor='white', linewidth=1.5)

    for bar, val in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1-score", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano: {filename}")


def plot_idf_analysis(vectorizer, filename_prefix):
    # analiza wag IDF wektoryzatora – identyfikacja słów rzadkich i pospolitych
    vocab    = vectorizer.get_feature_names_out()
    idf_vals = vectorizer.idf_
    idf_df   = pd.DataFrame({'token': vocab, 'idf': idf_vals}).sort_values('idf', ascending=False)

    idf_df.to_csv(tables_dir / "04_tfidf_idf_values.csv", index=False)

    # tokeny z najwyższym IDF – rzadkie, specyficzne dla pojedynczych dokumentów
    top_high = idf_df.head(30)
    fig, ax  = plt.subplots(figsize=(11, 8))
    ax.barh(top_high['token'][::-1], top_high['idf'][::-1],
            color='#3b82f6', edgecolor='white')
    ax.set_xlabel("Wartość IDF", fontsize=12)
    ax.set_title("Top 30 tokenów z najwyższym IDF\n(słowa rzadkie, specyficzne dla dokumentu)",
                 fontsize=13, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / f"{filename_prefix}_idf_highest.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano: {filename_prefix}_idf_highest.png")

    # tokeny z najniższym IDF – popularne, mało informatywne dla klasyfikacji
    top_low = idf_df.tail(30).sort_values('idf')
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(top_low['token'][::-1], top_low['idf'][::-1],
            color='#ef4444', edgecolor='white')
    ax.set_xlabel("Wartość IDF", fontsize=12)
    ax.set_title("Top 30 tokenów z najniższym IDF\n(słowa popularne, mało informatywne)",
                 fontsize=13, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / f"{filename_prefix}_idf_lowest.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano: {filename_prefix}_idf_lowest.png")

    # histogram rozkładu wartości IDF w całym słowniku
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(idf_vals, bins=80, color='#8b5cf6', alpha=0.85, edgecolor='white')
    ax.axvline(idf_vals.mean(), color='#ef4444', linewidth=2,
               linestyle='--', label=f'Średnia: {idf_vals.mean():.2f}')
    ax.axvline(np.median(idf_vals), color='#f97316', linewidth=2,
               linestyle=':', label=f'Mediana: {np.median(idf_vals):.2f}')
    ax.set_xlabel("Wartość IDF", fontsize=12)
    ax.set_ylabel("Liczba tokenów", fontsize=12)
    ax.set_title("Rozkład wartości IDF w słowniku TF-IDF",
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(figures_dir / f"{filename_prefix}_idf_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Zapisano: {filename_prefix}_idf_distribution.png")


# =========================================================
# WCZYTANIE DANYCH
# =========================================================
# wczytanie zbioru z pseudo-etykietami sentymentu wygenerowanymi przez RoBERTa
print("Wczytywanie danych...", flush=True)
df = pd.read_parquet(input_path)
df = df[df['clean_text'].str.strip().str.len() > 0].reset_index(drop=True)
print(f"Wczytano {len(df):,} rekordów")

# podział stratyfikowany – zachowanie proporcji klas w zbiorach treningowym i testowym
train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['sentiment_label']
)
train_df['label'] = train_df['sentiment_label'].map(label_map)
test_df['label']  = test_df['sentiment_label'].map(label_map)

print(f"Train: {len(train_df):,} | Test: {len(test_df):,}", flush=True)

# =========================================================
# 1. XGBoost + TF-IDF
# =========================================================
print("\n=== XGBoost + TF-IDF ===", flush=True)

# wektoryzacja TF-IDF – reprezentacja tekstów jako rzadka macierz cech częstości słów
print("Wektoryzacja TF-IDF...", flush=True)
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 1))
X_train = vectorizer.fit_transform(train_df['clean_text'])
X_test  = vectorizer.transform(test_df['clean_text'])
y_train = train_df['label']
y_test  = test_df['label']
print("Wektoryzacja zakończona.", flush=True)

# wizualizacja wag IDF – analiza słownika przed treningiem
print("Generowanie wizualizacji IDF...", flush=True)
plot_idf_analysis(vectorizer, filename_prefix="04_tfidf")

# trening XGBoost – gradient boosting na macierzy TF-IDF
# tree_method='hist' przyspiesza budowę drzew na rzadkich macierzach
print("Trening XGBoost...", flush=True)
xgb_model = XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    eval_metric='mlogloss',
    n_estimators=100,
    max_depth=4,
    learning_rate=0.2,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbosity=1,
    tree_method='hist'
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=20
)

print("Ewaluacja XGBoost...", flush=True)
xgb_preds  = xgb_model.predict(X_test)
xgb_report = classification_report(y_test, xgb_preds, target_names=label_names, output_dict=True)
xgb_f1     = f1_score(y_test, xgb_preds, average='macro')
xgb_acc    = accuracy_score(y_test, xgb_preds)

print(classification_report(y_test, xgb_preds, target_names=label_names))

pd.DataFrame(xgb_report).T.round(4).to_csv(tables_dir / "04_xgboost_classification_report.csv")
print("Zapisano: 04_xgboost_classification_report.csv")

plot_confusion_matrix(y_true=y_test, y_pred=xgb_preds,
                      title="Macierz pomyłek – XGBoost + TF-IDF",
                      filename="04_xgboost_confusion_matrix.png")
plot_class_f1(report_dict=xgb_report,
              title="F1-score per klasa – XGBoost + TF-IDF",
              filename="04_xgboost_f1_per_class.png")

# zapis modelu i wektoryzatora – oba wymagane do późniejszej klasyfikacji
print("Zapisywanie modelu XGBoost...", flush=True)
joblib.dump(xgb_model,  models_dir / "xgboost_model.pkl")
joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.pkl")
print("Zapisano: xgboost_model.pkl + tfidf_vectorizer.pkl")

# =========================================================
# 2. DistilRoBERTa fine-tuning
# =========================================================
print("\n=== Fine-tuning DistilRoBERTa (3 epoki) ===", flush=True)

device = 0 if torch.cuda.is_available() else -1
print(f"Urządzenie: {'GPU' if device == 0 else 'CPU'}", flush=True)

# tokenizacja – konwersja tekstów na sekwencje tokenów wymagane przez model transformerowy
model_name = "distilroberta-base"
tokenizer  = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["clean_text"], padding="max_length",
                     truncation=True, max_length=128)

print("Tokenizacja danych...", flush=True)
train_dataset = Dataset.from_pandas(train_df[['clean_text', 'label']].reset_index(drop=True))
test_dataset  = Dataset.from_pandas(test_df[['clean_text', 'label']].reset_index(drop=True))
train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset  = test_dataset.map(tokenize_function, batched=True)
print("Tokenizacja zakończona.", flush=True)

# inicjalizacja modelu klasyfikacji – głowica klasyfikacyjna inicjalizowana losowo,
# wagi transformera przenoszone z pre-treningu (transfer learning)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)

# konfiguracja treningu – ewaluacja i zapis checkpointów po każdej epoce
training_args = TrainingArguments(
    output_dir=str(project_root / "results" / "checkpoints"),
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    logging_steps=100,
    logging_strategy="steps"
)

def compute_metrics(eval_pred):
    # metryki ewaluacyjne obliczane po każdej epoce
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="macro")
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

print("Rozpoczynam trening...", flush=True)
trainer.train()

# ewaluacja końcowa – model wczytany z najlepszego checkpointu
print("Ewaluacja DistilRoBERTa...", flush=True)
eval_results      = trainer.evaluate()
roberta_preds_raw = trainer.predict(test_dataset)
roberta_preds     = np.argmax(roberta_preds_raw.predictions, axis=-1)
roberta_labels    = roberta_preds_raw.label_ids
roberta_report    = classification_report(
    roberta_labels, roberta_preds, target_names=label_names, output_dict=True
)
roberta_f1  = eval_results['eval_f1']
roberta_acc = eval_results['eval_accuracy']

print(classification_report(roberta_labels, roberta_preds, target_names=label_names))

pd.DataFrame(roberta_report).T.round(4).to_csv(tables_dir / "04_roberta_classification_report.csv")
print("Zapisano: 04_roberta_classification_report.csv")

plot_confusion_matrix(y_true=roberta_labels, y_pred=roberta_preds,
                      title="Macierz pomyłek – DistilRoBERTa",
                      filename="04_roberta_confusion_matrix.png")
plot_class_f1(report_dict=roberta_report,
              title="F1-score per klasa – DistilRoBERTa",
              filename="04_roberta_f1_per_class.png")

# zapis wytrenowanego modelu i tokenizatora
print("Zapisywanie modelu DistilRoBERTa...", flush=True)
roberta_save_path = models_dir / "distilroberta_finetuned"
trainer.save_model(str(roberta_save_path))
tokenizer.save_pretrained(str(roberta_save_path))
print("Zapisano: distilroberta_finetuned/")

# =========================================================
# PORÓWNANIE MODELI
# =========================================================
# zestawienie wyników obu modeli w jednej tabeli i na wykresie
results_df = pd.DataFrame({
    'Model':    ['XGBoost + TF-IDF', 'DistilRoBERTa (fine-tuned)'],
    'Accuracy': [round(xgb_acc, 4),  round(roberta_acc, 4)],
    'F1-macro': [round(xgb_f1, 4),   round(roberta_f1, 4)],
})
results_df.to_csv(tables_dir / "04_model_comparison.csv", index=False)

print("\n=== Porównanie modeli ===")
print(results_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
x     = np.arange(len(results_df))
width = 0.35

bars1 = ax.bar(x - width / 2, results_df['Accuracy'], width,
               label='Accuracy', color='#3b82f6', edgecolor='white')
bars2 = ax.bar(x + width / 2, results_df['F1-macro'], width,
               label='F1-macro', color='#10b981', edgecolor='white')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold')
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{bar.get_height():.3f}', ha='center', va='bottom',
            fontsize=11, fontweight='bold')

ax.set_ylabel("Wynik", fontsize=12)
ax.set_title("Porównanie modeli – Accuracy i F1-macro", fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(results_df['Model'], fontsize=11)
ax.set_ylim(0, 1.1)
ax.legend(fontsize=11)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(figures_dir / "04_model_comparison.png", dpi=300, bbox_inches='tight')
plt.close()
print("Zapisano: 04_model_comparison.png")

print("\nKrok 4 (Trening modeli sentymentu) zakończony.")