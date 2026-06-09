import duckdb
import pandas as pd
from pathlib import Path

# ścieżki projektu
project_root = Path(__file__).parent.parent
raw_path = project_root / "data" / "raw" / "tweets.parquet"
processed_dir = project_root / "data" / "raw"
sample_path  = processed_dir / "sample_tweets_500k.parquet"

processed_dir.mkdir(parents=True, exist_ok=True)

# ekstrakcja losowej próbki 200k rekordów bezpośrednio z pliku parquet
# przy użyciu DuckDB — dane nie są ładowane do pamięci RAM
con = duckdb.connect()

print("Ekstrakcja próbki 500k rekordów...", flush=True)

con.execute(f"""
    COPY (
        SELECT *
        FROM '{raw_path.as_posix()}'
        USING SAMPLE 500000 ROWS
    )
    TO '{sample_path.as_posix()}'
    (FORMAT PARQUET, COMPRESSION SNAPPY)
""")

con.close()

# weryfikacja wynikowego pliku
df_sample = pd.read_parquet(sample_path)

print(f"Próbka zapisana: {sample_path}")
print(f"Liczba rekordów: {len(df_sample):,}")
print(f"Kolumny:         {df_sample.columns.tolist()}")
print(f"\nPodgląd danych:")
print(df_sample.head(5))