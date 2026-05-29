import pandas as pd
import random


def generate_synthetic_data():
    # Seeds mixing English, Singlish, and pure Sinhala
    seeds = [
        "Labenawa 250,000 LKR wenakam honda conditions {url}",
        "Rs. 150,000 k dakwa minittu 5 kin laba ganna! Danma illum karanna : {url}",
        "Delivery was paused due to an incorrect house number. Please update your address here: {url} to continue delivery.",
        "ඔබගේ බැංකු ගිණුම අවහිර කර ඇත. කරුණාකර මෙම ලින්ක් එක ක්ලික් කර ඔබගේ ගිණුම සක්‍රිය කරන්න: {url}",
        "සුභපැතුම්! ඔබට රු. 500,000 ක දිනුමක්. මුදල් ලබාගැනීමට පිවිසෙන්න: {url}",
        "SL Post Alert: Address eka weradi nisa delivery eka nawaththala. Me link eken update karanna: {url}",
        "Dialog: Oyata 50GB free data hambela! Claim karanna me link eka click karanna: {url}"
    ]

    urls = ["https://slpost-lk.top", "https://bit.ly/lk-scam", "https://lka-bank.xyz", "https://rb.gy/8yvk9w"]

    synthetic_rows = []

    # Generate 60 variations
    for _ in range(60):
        seed = random.choice(seeds)
        url = random.choice(urls)
        message = seed.format(url=url)
        synthetic_rows.append({'text': message, 'label': 1})

    df_new = pd.DataFrame(synthetic_rows).drop_duplicates()
    return df_new


if __name__ == "__main__":
    new_data = generate_synthetic_data()
    df_train = pd.read_csv("data/train_data.csv")

    # Merge and shuffle
    df_final = pd.concat([df_train, new_data], ignore_index=True).sample(frac=1).reset_index(drop=True)
    df_final.to_csv("data/train_data.csv", index=False)

    print(f"✅ Injected {len(new_data)} Sinhala/Singlish/English phishing samples.")