import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Loading the Dataset
# Note: Path is adjusted to relative 'data' directory
try:
    dataframe = pd.read_csv("data/Zomato-data-.csv")
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: Dataset not found. Please ensure 'data/Zomato-data-.csv' exists.")
    exit()

print("\n--- First 5 rows of the dataset ---")
print(dataframe.head())

# 2. Data Cleaning (Converting Ratings to Float)
def handleRate(value):
    value = str(value).split('/')
    value = value[0]
    try:
        return float(value)
    except ValueError:
        return np.nan

dataframe['rate'] = dataframe['rate'].apply(handleRate)
print("\n--- After cleaning 'rate' column ---")
print(dataframe.head())

# 3. Data Exploration & Null Check
print("\n--- Dataframe Info ---")
dataframe.info()

print("\n--- Missing values count ---")
print(dataframe.isnull().sum())

# 4. Visualizing Restaurant Types
plt.figure(figsize=(10, 6))
sns.countplot(x=dataframe['listed_in(type)'])
plt.xlabel("Type of restaurant")
plt.title("Count of Restaurants by Type")
plt.savefig("restaurant_types_count.png")
print("\nVisualization saved: restaurant_types_count.png")

# 5. Votes by Restaurant Type
plt.figure(figsize=(10, 6))
grouped_data = dataframe.groupby('listed_in(type)')['votes'].sum()
result = pd.DataFrame({'votes': grouped_data})
plt.plot(result, c='green', marker='o')
plt.xlabel('Type of restaurant')
plt.ylabel('Votes')
plt.title("Total Votes by Restaurant Type")
plt.savefig("votes_by_type.png")
print("Visualization saved: votes_by_type.png")

# 6. Finding the Most Voted Restaurant
max_votes = dataframe['votes'].max()
restaurant_with_max_votes = dataframe.loc[dataframe['votes'] == max_votes, 'name']
print('\n--- Restaurant(s) with the maximum votes ---')
print(restaurant_with_max_votes)

# 7. Online Order Availability
plt.figure(figsize=(6, 4))
sns.countplot(x=dataframe['online_order'])
plt.title("Online Order Availability")
plt.savefig("online_orders.png")
print("Visualization saved: online_orders.png")

# 8. Ratings Distribution
plt.figure(figsize=(8, 6))
plt.hist(dataframe['rate'], bins=5)
plt.title('Ratings Distribution')
plt.xlabel('Rating')
plt.ylabel('Frequency')
plt.savefig("ratings_distribution.png")
print("Visualization saved: ratings_distribution.png")

# 9. Cost for Couples
plt.figure(figsize=(10, 6))
couple_data = dataframe['approx_cost(for two people)']
sns.countplot(x=couple_data)
plt.title("Approximate Cost for Two People")
plt.savefig("cost_for_two.png")
print("Visualization saved: cost_for_two.png")

# 10. Boxplot: Online vs Offline Ratings
plt.figure(figsize=(6, 6))
sns.boxplot(x='online_order', y='rate', data=dataframe)
plt.title("Online vs Offline Ratings")
plt.savefig("online_vs_offline_ratings.png")
print("Visualization saved: online_vs_offline_ratings.png")

# 11. Heatmap: Order Mode vs. Restaurant Type
plt.figure(figsize=(10, 8))
pivot_table = dataframe.pivot_table(index='listed_in(type)', columns='online_order', aggfunc='size', fill_value=0)
sns.heatmap(pivot_table, annot=True, cmap='YlGnBu', fmt='d')
plt.title('Heatmap: Restaurant Type vs Online Order')
plt.xlabel('Online Order')
plt.ylabel('Listed In (Type)')
plt.savefig("heatmap.png")
print("Visualization saved: heatmap.png")

print("\nAnalysis complete. Visualizations saved as PNG files.")
