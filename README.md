# System analizy sentymentu i tematów tweetów

Prototypowy system do automatycznej analizy krótkich tekstów z mediów społecznościowych pod kątem sentymentu oraz klasyfikacji tematycznej.

## Opis projektu

System składa się z dwóch głównych części:

- **Pipeline analityczny** (`src/pipeline.py`) – moduł odpowiedzialny za preprocessowanie tekstu, analizę sentymentu oraz przypisywanie tematów.
- **Aplikacja webowa** (`app/streamlit_app.py`) – interfejs użytkownika umożliwiający analizę pojedynczych tekstów, zbiorów danych z plików oraz pobieranie tweetów bezpośrednio z platformy X.

## Instalacja

1. Sklonuj repozytorium:
   ```bash
   git clone https://github.com/amikolajewski/analiza_sentymentu_klasyfikacja_tematyczna_tweetow
   cd analiza_sentymentu_klasyfikacja_tematyczna_tweetow
   ```

2. Utwórz środowisko wirtualne (wymagany Python 3.12):
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Linux / macOS
   .venv\Scripts\activate             # Windows
   ```

3. Zainstaluj zależności:
   ```bash
   pip install -r requirements.txt
   ```

## Uruchomienie aplikacji

```bash
streamlit run app/streamlit_app.py
```

## Struktura projektu

```
├── app/
│   └── streamlit_app.py
├── src/
│   ├── pipeline.py
│   └── preprocessing/
├── analysis/          # Skrypty analityczne (01–05)
├── scripts/           # Skrypty pomocnicze
├── data/              # Dane (wykluczone z repozytorium)
├── models/            # Modele (wykluczone z repozytorium)
├── results/           # Wyniki i wizualizacje (wykluczone)
├── requirements.txt
└── README.md
```

## Uwagi

- Foldery `data/`, `models/` oraz `results/` zostały wykluczone z repozytorium ze względu na dużą wielkość plików.
- Modele można odtworzyć za pomocą skryptów znajdujących się w folderze `analysis/` (trenowanie modeli). i `scripts/` (pobieranie zbioru danych i sampling)
- Do korzystania z funkcji pobierania tweetów z API X wymagany jest Bearer Token.

## Autor

Adam Mikołajewski
