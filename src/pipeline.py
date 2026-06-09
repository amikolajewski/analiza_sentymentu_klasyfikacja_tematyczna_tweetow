import re
import torch
from pathlib import Path
from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from fast_langdetect import detect

project_root = Path(__file__).parent.parent
models_dir   = project_root / "models"

# mapowanie etykiet numerycznych na tekstowe
LABEL_MAP = {'LABEL_0': 'negative', 'LABEL_1': 'neutral', 'LABEL_2': 'positive'}


def _patch_torch_load_cpu():
    # wymusza wczytywanie tensorów na CPU niezależnie od urządzenia zapisu
    original = torch.load

    def cpu_load(*args, **kwargs):
        kwargs.setdefault('map_location', torch.device('cpu'))
        return original(*args, **kwargs)

    torch.load = cpu_load
    return original


def _restore_torch_load(original):
    torch.load = original


class TweetAnalysisPipeline:

    def __init__(self,
                 sentiment_model_path: Path,
                 bertopic_model_path:  Path = None,
                 embedding_model_path: Path = None):

        self.device = -1
        print("Urządzenie: CPU", flush=True)

        # wczytanie fine-tuned modelu sentymentu i tokenizatora
        print("Ładowanie modelu sentymentu...", flush=True)
        self.sentiment_tokenizer = AutoTokenizer.from_pretrained(str(sentiment_model_path))
        self.sentiment_model     = AutoModelForSequenceClassification.from_pretrained(
            str(sentiment_model_path)
        )
        self.sentiment_classifier = hf_pipeline(
            "sentiment-analysis",
            model=self.sentiment_model,
            tokenizer=self.sentiment_tokenizer,
            device=self.device
        )

        # wczytanie modelu BERTopic z wymuszonym mapowaniem na CPU
        # model embeddingów przekazywany do BERTopic.load() eliminuje pobieranie
        # modelu z internetu przy każdym uruchomieniu systemu
        self.topic_model   = None
        self.topic_info_df = None

        if bertopic_model_path and Path(bertopic_model_path).exists():
            print("Ładowanie modelu BERTopic (CPU)...", flush=True)
            try:
                from bertopic import BERTopic

                embedding_model = SentenceTransformer(str(embedding_model_path)) \
                    if embedding_model_path and Path(embedding_model_path).exists() \
                    else "all-MiniLM-L6-v2"

                original = _patch_torch_load_cpu()
                try:
                    self.topic_model = BERTopic.load(str(bertopic_model_path),
                                                     embedding_model=embedding_model)
                finally:
                    _restore_torch_load(original)

                self.topic_info_df = self.topic_model.get_topic_info()
                print("Model BERTopic załadowany.", flush=True)

            except Exception as e:
                print(f"Nie udało się załadować BERTopic: {e}", flush=True)
                self.topic_model = None

        print("Pipeline gotowy.", flush=True)

    def detect_language(self, text: str) -> str:
        # wykrywa język tekstu – zwraca kod ISO 639-1 lub 'unknown'
        if not isinstance(text, str) or len(text.strip()) < 15:
            return 'unknown'
        try:
            results = detect(text, model='full', k=1)
            if results and results[0]['score'] >= 0.6:
                return results[0]['lang'].lower()
            return 'unknown'
        except Exception:
            return 'unknown'

    def clean_text(self, text: str) -> str:
        # usuwanie URL-i, wzmianek, hashtagów i znaków niealfabetycznych
        if not isinstance(text, str):
            return ""
        text = re.sub(r'http\S+|www\.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.lower().strip()

    def analyze(self, text: str) -> dict:
        clean = self.clean_text(text)

        if len(clean) < 5:
            return {"error": "Tweet zbyt krótki po preprocessingu.", "text": text}

        # detekcja języka – ostrzeżenie jeśli tekst nie jest w języku angielskim
        lang    = self.detect_language(text)
        warning = None
        if lang not in ('en', 'unknown'):
            warning = (f"Tekst może nie być w języku angielskim "
                       f"(wykryty język: {lang}). "
                       f"Wyniki analizy mogą być nieprawidłowe.")

        # klasyfikacja sentymentu z mapowaniem etykiet
        sentiment_result = self.sentiment_classifier(
            clean, truncation=True, max_length=128
        )[0]
        sentiment_label = LABEL_MAP.get(sentiment_result['label'], sentiment_result['label'])

        # klasyfikacja tematyczna – topic_id == -1 oznacza brak przypisania
        topic_info = None
        if self.topic_model:
            original = _patch_torch_load_cpu()
            try:
                topics, probs = self.topic_model.transform([clean])
            finally:
                _restore_torch_load(original)

            topic_id = topics[0]

            if topic_id != -1:
                topic_words = self.topic_model.get_topic(topic_id)
                topic_row   = self.topic_info_df[self.topic_info_df['Topic'] == topic_id]
                topic_name  = topic_row['Name'].values[0] if not topic_row.empty else "Unknown"

                topic_info = {
                    "topic_id":    int(topic_id),
                    "topic_name":  topic_name,
                    "top_words":   [word for word, _ in topic_words[:8]],
                    "probability": round(float(probs[0]), 4) if probs is not None else None
                }

        return {
            "text":       text,
            "clean_text": clean,
            "warning":    warning,
            "sentiment": {
                "label": sentiment_label,
                "score": round(sentiment_result['score'], 4)
            },
            "topic": topic_info
        }

    def print_result(self, result: dict):
        # czytelne wypisanie wyniku analizy w konsoli
        if "error" in result:
            print(f"Błąd: {result['error']}")
            return

        print("\n" + "=" * 55)
        print(f"Tweet:      {result['text']}")
        print(f"Clean:      {result['clean_text']}")

        if result.get('warning'):
            print(f"Ostrzeżenie: {result['warning']}")

        print("-" * 55)
        print(f"Sentyment:  {result['sentiment']['label'].upper()} "
              f"(pewność: {result['sentiment']['score']})")
        print("-" * 55)
        if result['topic']:
            print(f"Temat ID:   {result['topic']['topic_id']}")
            print(f"Nazwa:      {result['topic']['topic_name']}")
            print(f"Słowa:      {', '.join(result['topic']['top_words'])}")
            print(f"P(temat):   {result['topic']['probability']}")
        else:
            print("Temat:      brak przypisania (outlier)")
        print("=" * 55)


# =========================================================
# Testowe wykorzystanie
# =========================================================
if __name__ == "__main__":
    pipeline = TweetAnalysisPipeline(
        sentiment_model_path = models_dir / "distilroberta_finetuned",
        bertopic_model_path  = models_dir / "bertopic_model",
        embedding_model_path = models_dir / "sentence_transformer"
    )

    tweet = "I really love how the new iPhone looks, but the battery life is terrible..."
    pipeline.print_result(pipeline.analyze(tweet))

    tweets = [
        "The election results are absolutely shocking, democracy is under threat.",
        "Just watched the NBA finals, incredible game from start to finish!",
        "New climate report shows record temperatures across the globe.",
    ]

    for t in tweets:
        pipeline.print_result(pipeline.analyze(t))