import sys
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Analiza Tweetów", page_icon="🦉", layout="wide")

st.markdown("""
<style>
    .stButton>button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# dodanie katalogu głównego projektu do ścieżki – umożliwia import z src/
sys.path.append(str(Path(__file__).parent.parent))
from src.pipeline import TweetAnalysisPipeline

st.title("System analizy sentymentu i tematów tweetów")
st.caption("Prototyp demonstracyjny")


@st.cache_resource
def load_pipeline():
    # wczytanie modeli jednorazowo – cache_resource zapobiega ponownemu ładowaniu
    project_root = Path(__file__).parent.parent
    return TweetAnalysisPipeline(
        sentiment_model_path = project_root / "models" / "distilroberta_finetuned",
        bertopic_model_path  = project_root / "models" / "bertopic_model",
        embedding_model_path = project_root / "models" / "sentence_transformer"
    )


def sentiment_icon(label: str) -> str:
    return {'positive': '🟢', 'negative': '🔴', 'neutral': '🟡'}.get(label.lower(), '⚪')


def render_single_result(result: dict):
    # wyświetlenie wyniku analizy pojedynczego tweeta
    if "error" in result:
        st.error(result["error"])
        return

    label = result['sentiment']['label']
    icon  = sentiment_icon(label)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Sentyment", f"{icon} {label.upper()}")
    with col2:
        st.metric("Pewność modelu", f"{result['sentiment']['score']:.1%}")
    with col3:
        if result.get('topic'):
            st.metric("Temat ID", result['topic']['topic_id'])
        else:
            st.metric("Temat", "outlier")

    if result.get('topic'):
        st.write("**Nazwa tematu:**", result['topic']['topic_name'])
        st.write("**Słowa kluczowe:**", ", ".join(result['topic']['top_words']))

    with st.expander("Szczegóły JSON"):
        st.json(result)


def render_batch_results(results: list):
    # wyświetlenie zbiorczych wyników – tabela i statystyki
    if not results:
        return

    rows = []
    for r in results:
        if "error" not in r:
            rows.append({
                "tweet":     r['text'][:100] + "..." if len(r['text']) > 100 else r['text'],
                "sentyment": r['sentiment']['label'],
                "pewność":   f"{r['sentiment']['score']:.1%}",
                "temat":     r['topic']['topic_name'] if r.get('topic') else "outlier",
            })

    if not rows:
        st.warning("Brak wyników do wyświetlenia.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    # statystyki zbiorcze
    st.subheader("Statystyki zbiorcze")
    col1, col2 = st.columns(2)
    with col1:
        st.bar_chart(df['sentyment'].value_counts())
        st.caption("Rozkład sentymentu")
    with col2:
        st.bar_chart(df['temat'].value_counts().head(10))
        st.caption("Top 10 tematów")

    # eksport wyników do CSV
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Pobierz wyniki jako CSV",
        data=csv,
        file_name="wyniki_analizy.csv",
        mime="text/csv"
    )


# =========================================================
# ŁADOWANIE PIPELINE
# =========================================================
with st.spinner("Ładowanie modeli – może potrwać chwilę..."):
    pipeline = load_pipeline()

# =========================================================
# BOCZNY PANEL
# =========================================================
with st.sidebar:
    st.header("🔑 Twitter API")
    st.caption("Bearer Token wymagany do pobierania tweetów")

    bearer_token = st.text_input("Bearer Token", type="password")
    api_ready    = bool(bearer_token)

    if api_ready:
        import tweepy
        client = tweepy.Client(bearer_token=bearer_token)
        st.success("API gotowe")
    else:
        client = None
        st.info("Podaj Bearer Token żeby odblokować funkcje API")

    st.divider()
    st.header("⚙️ Ustawienia analizy")
    max_results = st.slider("Liczba tweetów z API", 5, 50, 10)
    lang_filter = st.selectbox("Język tweetów (API)", ["en", "pl", "de", "fr", "es"])
    text_column_hint = st.text_input(
        "Nazwa kolumny z tekstem (CSV/Parquet)",
        value="tweet"
    )

# =========================================================
# ZAKŁADKI
# =========================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "(1) Analiza tekstu",
    "(2) Analiza pliku",
    "(3) Szukaj po frazie",
    "(4) Tweety użytkownika",
    "(5) Porównaj użytkowników",
    "(6) Analiza hashtagu"
])

# ==================== TAB 1: Analiza pojedynczego tekstu ====================
with tab1:
    st.subheader("Wpisz dowolny tekst do analizy")
    tweet_text = st.text_area(
        "Tweet", height=120,
        placeholder="Np. The new iPhone is amazing but the price is ridiculous..."
    )

    if st.button("Analizuj", type="primary", key="analyze_text"):
        if tweet_text.strip():
            with st.spinner("Analizuję..."):
                result = pipeline.analyze(tweet_text)
            render_single_result(result)
        else:
            st.warning("Wpisz tekst tweeta.")

# ==================== TAB 2: Analiza pliku ====================
with tab2:
    st.subheader("Wgraj plik z tweetami do analizy zbiorczej")
    st.caption("Obsługiwane formaty: CSV, TSV, Parquet, TXT (jeden tweet per linia)")

    uploaded_file = st.file_uploader(
        "Wybierz plik",
        type=["csv", "tsv", "parquet", "txt"],
        help="CSV/TSV: plik musi zawierać kolumnę z tekstem. TXT: jeden tweet per linia."
    )

    if uploaded_file is not None:
        try:
            file_ext = uploaded_file.name.split('.')[-1].lower()

            # wczytanie pliku w zależności od formatu
            if file_ext == 'csv':
                df_input = pd.read_csv(uploaded_file)
            elif file_ext == 'tsv':
                df_input = pd.read_csv(uploaded_file, sep='\t')
            elif file_ext == 'parquet':
                df_input = pd.read_parquet(uploaded_file)
            elif file_ext == 'txt':
                lines    = uploaded_file.read().decode('utf-8').splitlines()
                df_input = pd.DataFrame({'tweet': [l for l in lines if l.strip()]})
            else:
                st.error("Nieobsługiwany format pliku.")
                df_input = None

            if df_input is not None:
                st.success(f"Wczytano: **{uploaded_file.name}** ({len(df_input):,} wierszy)")

                with st.expander("Podgląd wczytanych danych"):
                    st.dataframe(df_input.head(10), use_container_width=True)

                # wybór kolumny z tekstem
                if file_ext in ['csv', 'tsv', 'parquet']:
                    available_cols = df_input.columns.tolist()
                    default_col    = text_column_hint \
                        if text_column_hint in available_cols \
                        else available_cols[0]
                    text_col = st.selectbox(
                        "Kolumna z tekstem tweetów",
                        options=available_cols,
                        index=available_cols.index(default_col)
                    )
                else:
                    text_col = 'tweet'

                st.info(f"Liczba tweetów do analizy: {len(df_input):,}")

                if st.button("Analizuj zbiór", type="primary", key="analyze_file"):
                    texts    = df_input[text_col].dropna().astype(str).tolist()
                    results  = []
                    progress = st.progress(0, text="Analizuję tweety...")

                    for i, text in enumerate(texts):
                        results.append(pipeline.analyze(text))
                        progress.progress(
                            (i + 1) / len(texts),
                            text=f"Analizuję tweet {i+1}/{len(texts)}..."
                        )

                    progress.empty()
                    st.success(f"Zakończono analizę {len(results):,} tweetów.")
                    render_batch_results(results)

        except Exception as e:
            st.error(f"Błąd podczas wczytywania pliku: {str(e)}")

# ==================== TAB 3: Szukaj po frazie ====================
with tab3:
    st.subheader("Wyszukaj tweety po frazie lub słowie kluczowym")
    st.caption("Wymaga Bearer Token w panelu bocznym")

    query            = st.text_input("Fraza / słowo kluczowe",
                                     placeholder="Np. iPhone, climate change, ChatGPT")
    exclude_retweets = st.checkbox("Wyklucz retweety", value=True)

    if st.button("Szukaj i analizuj", type="primary", key="search_phrase"):
        if not api_ready:
            st.error("Podaj Bearer Token w panelu bocznym.")
        elif not query.strip():
            st.warning("Wpisz frazę do wyszukania.")
        else:
            try:
                search_query = query
                if exclude_retweets:
                    search_query += " -is:retweet"
                search_query += f" lang:{lang_filter}"

                with st.spinner(f"Pobieranie tweetów: '{query}'..."):
                    response = client.search_recent_tweets(
                        query=search_query,
                        max_results=max_results,
                        tweet_fields=["created_at", "author_id", "public_metrics"]
                    )

                if response.data:
                    st.success(f"Pobrano {len(response.data)} tweetów")
                    with st.spinner("Analizuję..."):
                        results = [pipeline.analyze(t.text) for t in response.data]
                    render_batch_results(results)
                else:
                    st.info("Nie znaleziono tweetów dla podanej frazy.")

            except Exception as e:
                st.error(f"Błąd: {str(e)}")

# ==================== TAB 4: Tweety użytkownika ====================
with tab4:
    st.subheader("Pobierz i analizuj tweety wybranego użytkownika")
    st.caption("Wymaga Bearer Token w panelu bocznym")

    username        = st.text_input("Nazwa użytkownika (bez @)", placeholder="elonmusk")
    exclude_replies = st.checkbox("Wyklucz odpowiedzi", value=True)

    if st.button("Pobierz i analizuj", type="primary", key="analyze_user"):
        if not api_ready:
            st.error("Podaj Bearer Token w panelu bocznym.")
        elif not username.strip():
            st.warning("Podaj nazwę użytkownika.")
        else:
            try:
                with st.spinner(f"Pobieranie tweetów @{username}..."):
                    user     = client.get_user(username=username)
                    response = client.get_users_tweets(
                        id=user.data.id,
                        max_results=max_results,
                        tweet_fields=["created_at", "public_metrics"],
                        exclude=["replies"] if exclude_replies else []
                    )

                if response.data:
                    st.success(f"Pobrano {len(response.data)} tweetów @{username}")
                    with st.spinner("Analizuję..."):
                        results = [pipeline.analyze(t.text) for t in response.data]
                    render_batch_results(results)
                else:
                    st.info("Brak tweetów lub konto jest chronione.")

            except Exception as e:
                st.error(f"Błąd: {str(e)}")

# ==================== TAB 5: Porównanie użytkowników ====================
with tab5:
    st.subheader("Porównaj sentyment dwóch użytkowników")
    st.caption("Wymaga Bearer Token w panelu bocznym")

    col1, col2 = st.columns(2)
    with col1:
        user1 = st.text_input("Użytkownik 1 (bez @)", placeholder="elonmusk", key="u1")
    with col2:
        user2 = st.text_input("Użytkownik 2 (bez @)", placeholder="tim_cook", key="u2")

    if st.button("Porównaj", type="primary", key="compare_users"):
        if not api_ready:
            st.error("Podaj Bearer Token w panelu bocznym.")
        elif not user1.strip() or not user2.strip():
            st.warning("Podaj obu użytkowników.")
        else:
            try:
                summary = {}
                for uname in [user1, user2]:
                    with st.spinner(f"Pobieranie @{uname}..."):
                        user     = client.get_user(username=uname)
                        response = client.get_users_tweets(
                            id=user.data.id,
                            max_results=max_results,
                            tweet_fields=["created_at"]
                        )

                    if response.data:
                        with st.spinner(f"Analizuję @{uname}..."):
                            results    = [pipeline.analyze(t.text) for t in response.data]
                            sentiments = [r['sentiment']['label'] for r in results
                                          if "error" not in r]
                        summary[f"@{uname}"] = pd.Series(sentiments).value_counts()

                if summary:
                    df_compare = pd.DataFrame(summary).fillna(0).astype(int)
                    st.subheader("Porównanie rozkładu sentymentu")
                    st.bar_chart(df_compare)
                    st.dataframe(df_compare, use_container_width=True)

            except Exception as e:
                st.error(f"Błąd: {str(e)}")

# ==================== TAB 6: Analiza hashtagu ====================
with tab6:
    st.subheader("Analizuj tweety z wybranym hashtagiem")
    st.caption("Wymaga Bearer Token w panelu bocznym")

    hashtag = st.text_input("Hashtag (bez #)", placeholder="AI, climate, bitcoin")

    if st.button("Analizuj hashtag", type="primary", key="analyze_hashtag"):
        if not api_ready:
            st.error("Podaj Bearer Token w panelu bocznym.")
        elif not hashtag.strip():
            st.warning("Podaj hashtag.")
        else:
            try:
                search_query = f"#{hashtag} -is:retweet lang:{lang_filter}"

                with st.spinner(f"Pobieranie tweetów z #{hashtag}..."):
                    response = client.search_recent_tweets(
                        query=search_query,
                        max_results=max_results,
                        tweet_fields=["created_at", "public_metrics"]
                    )

                if response.data:
                    st.success(f"Pobrano {len(response.data)} tweetów z #{hashtag}")
                    with st.spinner("Analizuję..."):
                        results = [pipeline.analyze(t.text) for t in response.data]
                    render_batch_results(results)
                else:
                    st.info(f"Nie znaleziono tweetów z #{hashtag}.")

            except Exception as e:
                st.error(f"Błąd: {str(e)}")