import matplotlib.pyplot as plt
import pandas as pd

# reading the database
# data = pd.read_csv("tips.csv")
#
# # Scatter plot with day against tip
# plt.scatter(data['day'], data['tip'], c=data['size'],
#             s=data['total_bill'])
#
# # Adding Title to the Plot
# plt.title("Scatter Plot")
#
# # Setting the X and Y labels
# plt.xlabel('Day')
# plt.ylabel('Tip')
#
# plt.colorbar()
#
# plt.show()

# reading the database
data = pd.read_csv("tips.csv")

# Scatter plot with day against tip
plt.plot(data['tip'])
plt.plot(data['size'])

# Adding Title to the Plot
plt.title("Line Chart")

# Setting the X and Y labels
plt.xlabel('Day')
plt.ylabel('Tip')

plt.show()

# reading the database
# data = pd.read_csv("tips.csv")
#
# # Bar chart with day against tip
# plt.bar(data['day'], data['tip'])
#
# plt.title("Bar Chart")
#
# # Setting the X and Y labels
# plt.xlabel('Day')
# plt.ylabel('Tip')
#
# # Adding the legends
# plt.show()

# reading the database
# data = pd.read_csv("tips.csv")
#
# # histogram of total_bills
# plt.hist(data['total_bill'])
#
# plt.title("Histogram")
#
# # Adding the legends
# plt.show()

# Import libraries
# from matplotlib import pyplot as plt
#
# # Creating dataset
# cars = ['AUDI', 'BMW', 'FORD',
#         'TESLA', 'JAGUAR', 'MERCEDES']
#
# data = [23, 17, 35, 29, 12, 41]
#
# # Creating plot
# fig = plt.figure(figsize=(10, 7))
# plt.pie(data, labels=cars)
#
# # show plot
# plt.show()

# Import libraries
# import matplotlib.pyplot as plt
# import numpy as np
#
#
# # Creating dataset
# np.random.seed(10)
# data = np.random.normal(100, 20, 200)
#
# fig = plt.figure(figsize =(10, 7))
#
# # Creating plot
# plt.boxplot(data)
#
# # show plot
# plt.show()

# importing the modules
# import numpy as np
# import seaborn as sn
# import matplotlib.pyplot as plt
#
# # generating 2-D 10x10 matrix of random numbers
# # from 1 to 100
# data = np.random.randint(low=1,
#                          high=100,
#                          size=(10, 10))
# print("The data to be plotted:\n")
# print(data)
#
# # plotting the heatmap
# hm = sn.heatmap(data=data)
#
# # displaying the plotted heatmap
# plt.show()
