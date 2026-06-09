import re
import pandas as pd
from fast_langdetect import detect


def detect_language(text: str) -> str:
    if not isinstance(text, str) or len(text.strip()) < 15:
        return 'unknown'
    try:
        results = detect(text, model='full', k=1)
        if not results or results[0]['score'] < 0.6:
            return 'unknown'
        return results[0]['lang'].lower()
    except Exception:
        return 'unknown'


def clean_text(text: str) -> str:
    # usuwa URL-e, wzmianki, hashtagi i znaki specjalne
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()


def preprocess_and_filter_english(
    df: pd.DataFrame,
    text_column: str = 'tweet'
) -> tuple[pd.DataFrame, pd.DataFrame]:

    df = df.copy()

    print("Wykrywanie języka...", flush=True)
    df['language'] = df[text_column].apply(detect_language)

    # rozkład języków przed filtracją
    lang_counts = df['language'].value_counts().reset_index()
    lang_counts.columns = ['language', 'count']
    lang_counts['percent'] = (lang_counts['count'] / len(df) * 100).round(2)

    print(f"Wykryto {lang_counts['language'].nunique()} języków.")
    print(lang_counts.head(15).to_string(index=False))

    df_en = df[df['language'] == 'en'].copy()
    print(f"\nPo filtracji EN: {len(df_en):,} rekordów "
          f"({len(df_en) / len(df) * 100:.1f}% całości)")

    print("Czyszczenie tekstu...", flush=True)
    df_en['clean_text'] = df_en[text_column].apply(clean_text)

    # usunięcie tweetów zbyt krótkich po czyszczeniu
    df_en = df_en[df_en['clean_text'].str.len() > 15].reset_index(drop=True)
    print(f"Po usunięciu krótkich tweetów: {len(df_en):,} rekordów")

    return df_en, lang_counts