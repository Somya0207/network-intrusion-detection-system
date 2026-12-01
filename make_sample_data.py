import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("cicids2017_downsampled.csv")
_, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Label'])

benign = test[test['Label'] == 'BENIGN'].sample(n=1200, random_state=1)
attacks = (test[test['Label'] != 'BENIGN']
           .sample(frac=1, random_state=1)
           .groupby('Label')
           .head(40))

sample = pd.concat([benign, attacks]).sample(frac=1, random_state=1)
sample.to_csv("dashboard_sample_data.csv", index=False)
print(sample['Label'].value_counts())