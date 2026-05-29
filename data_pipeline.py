import pandas as pd
from sklearn.model_selection import train_test_split
import os


def build_pipeline():
    print("🚀 Starting Data Engineering Pipeline...")

    # Ensure the output directory exists
    os.makedirs("data", exist_ok=True)

    # ---------------------------------------------------------
    # STEP 1 & 2: EXTRACT AND TRANSFORM ENGLISH SMS DATA
    # ---------------------------------------------------------
    print("📥 Pulling English SMS data...")
    sms_url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df_sms = pd.read_csv(sms_url, sep='\t', header=None, names=['label', 'text'])

    # Clean duplicates found in EDA phase
    initial_sms_len = len(df_sms)
    df_sms = df_sms.drop_duplicates()
    print(f"   🧹 Dropped {initial_sms_len - len(df_sms)} duplicates from English data.")

    # Map text labels to binary integers (0 = Safe, 1 = Phishing)
    df_sms['label'] = df_sms['label'].map({'ham': 0, 'spam': 1})

    # ---------------------------------------------------------
    # STEP 1 & 2: EXTRACT AND TRANSFORM UOM SINGLISH DATA
    # ---------------------------------------------------------
    print("📥 Pulling UOM Sinhala-English data...")
    uom_url = "https://huggingface.co/datasets/NLPC-UOM/Sinhala-English-Code-Mixed-Code-Switched-Dataset/resolve/main/sentence-level-annotation.csv"
    df_uom = pd.read_csv(uom_url)

    # Rename 'Sentence' to 'text' to match the English dataset
    df_uom = df_uom.rename(columns={"Sentence": "text"})

    # Force label all regional text as '0' (Safe/Ham)
    df_uom = df_uom[['text']].copy()
    df_uom['label'] = 0

    # ---------------------------------------------------------
    # STEP 3: ADDRESS CLASS IMBALANCE (DOWNSAMPLING)
    # ---------------------------------------------------------
    print("⚖️ Balancing dataset classes...")

    # Separate all spam (1) and all ham (0)
    df_spam = df_sms[df_sms['label'] == 1]

    # Combine English Ham and UOM Ham into one massive pool
    df_english_ham = df_sms[df_sms['label'] == 0]
    df_all_ham = pd.concat([df_english_ham, df_uom], ignore_index=True)

    # Downsample the massive Ham pool to 2,500 samples to prevent overfitting
    # We use random_state=42 to ensure the same 2,500 are picked every time we run this
    target_ham_count = 2500
    df_ham_downsampled = df_all_ham.sample(n=target_ham_count, random_state=42)

    # Combine the downsampled Ham with the Spam
    df_final = pd.concat([df_spam, df_ham_downsampled], ignore_index=True)

    # Drop any nulls just in case, and shuffle the dataset completely
    df_final = df_final.dropna(subset=['text', 'label'])
    df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

    # ---------------------------------------------------------
    # STEP 4: TRAIN/TEST SPLIT AND EXPORT (LOAD)
    # ---------------------------------------------------------
    print("💾 Splitting and saving to disk...")
    # 80% for training, 20% for testing. 'stratify' ensures the spam/ham ratio stays consistent in both files.
    train_df, test_df = train_test_split(df_final, test_size=0.2, random_state=42, stratify=df_final['label'])

    train_df.to_csv("data/train_data.csv", index=False)
    test_df.to_csv("data/test_data.csv", index=False)

    print(f"\n✅ Pipeline Complete!")
    print(f"📊 Final Dataset Size: {len(df_final)} rows")
    print(f"   - Spam (Class 1): {len(df_spam)}")
    print(f"   - Ham  (Class 0): {target_ham_count}")
    print(f"📁 Training samples: {len(train_df)} | Testing samples: {len(test_df)}")
    print("Ready for Model Training!")


if __name__ == "__main__":
    build_pipeline()