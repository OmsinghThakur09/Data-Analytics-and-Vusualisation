import pandas as pd

# importing data from csv file
# df1 = pd.read_csv("cars.csv")
# print(df1.head(10))

# exporting data frame to csv file
scores = {'Name': ['rohit', 'dhavan', 'kohli', 'shreyas'],
          'Score': [64, 48, 100, 72]}

df2 = pd.DataFrame(scores)
print(df2)

df2.to_csv("score.csv", index=False)
