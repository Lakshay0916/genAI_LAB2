import json
from datasets import load_dataset

def prepare_news_data():
    print("📥 Downloading CNN/DailyMail dataset...")
    # Increased to 3000 for better generalization
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="train[:3000]")
    
    formatted_data = []

    # FIX 1: Explicit brevity instruction baked into every training sample.
    # The original template had no length guidance, so the model never learned
    # to be concise. Adding "in 2-3 sentences" anchors the output length.
    alpaca_template = (
        "Below is a news article. Write a concise summary in 2-3 sentences "
        "that captures only the key highlights.\n\n"
        "### Instruction:\nSummarize this news article in 2-3 sentences.\n\n"
        "### Input:\n{}\n\n### Response:\n{}"
    )

    skipped = 0
    for item in dataset:
        article   = item['article'].strip()
        highlights = item['highlights'].strip()

        # FIX 2: Filter out low-quality samples.
        # Very short articles or highlights hurt training signal.
        if len(article.split()) < 50 or len(highlights.split()) < 10:
            skipped += 1
            continue

        # FIX 3: Truncate articles to ~400 words so they fit in max_seq_length=512
        # without cutting off the ### Response: section (which is what actually
        # gets learned). Original 256 tokens often truncated the response entirely.
        words = article.split()
        if len(words) > 400:
            article = " ".join(words[:400])

        full_text = alpaca_template.format(article, highlights)
        formatted_data.append({"text": full_text})

    with open("news_train_data.jsonl", "w") as f:
        for entry in formatted_data:
            f.write(json.dumps(entry) + "\n")
    
    print(f"✅ Created news_train_data.jsonl with {len(formatted_data)} articles.")
    print(f"   (Skipped {skipped} low-quality samples)")

if __name__ == "__main__":
    prepare_news_data()