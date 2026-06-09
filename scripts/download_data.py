from datasets import load_dataset
import os

OUT_PATH = "../data/raw/tweets.parquet"

def main():
    dataset = load_dataset("enryu43/twitter100m_tweets", split="train", streaming=False)
    os.makedirs("data/raw", exist_ok=True)
    dataset.to_parquet(OUT_PATH)
    print(f"Saved {len(dataset)} records to {OUT_PATH}")

if __name__ == "__main__":
    main()