import pandas as pd
from sklearn.metrics import classification_report
data = pd.read_csv('output.csv')
data_filtered = data

print(classification_report(data_filtered['label'].to_numpy(), data_filtered['predicted_label'].to_numpy()))

