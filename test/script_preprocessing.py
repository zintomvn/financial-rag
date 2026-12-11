import pandas as pd
import json

with open("../datasets/FinTMMBench/data/News.json", 'r') as file:
    schema = json.load(file)
# df = pd.read_csv("datasets/FinTMMBench/data/schema.xlsx")
# print(df.head(10))
print(schema[0].items())