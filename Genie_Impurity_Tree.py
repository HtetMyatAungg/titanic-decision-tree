import pandas as pd

titanic_data = pd.read_csv('Titanic-Dataset.csv')
def calculate_gini(data_subset):
    total = len(data_subset)
    if total == 0:
        return 0
    
    # Count survivors in THIS subset
    survived_count = sum(1 for row in data_subset if row.Survived == 1)
    
    p_survived = survived_count / total
    p_died = (total - survived_count) / total
    
    return 1 - (p_survived**2 + p_died**2)

# Now, let's use Pandas to create subsets and test your splits
females = [row for row in titanic_data.itertuples() if row.Sex == 'female']
males = [row for row in titanic_data.itertuples() if row.Sex == 'male']
upper_class = [row for row in titanic_data.itertuples() if row.Pclass == 1 or row.Pclass == 2]

gini_females = calculate_gini(females)
gini_males = calculate_gini(males)
gini_upper_class = calculate_gini(upper_class)
def calculate_sex_split(parent_data, left_child, right_child):
    # 1. Get Gini of the parent (the whole group before splitting)
    parent_gini = calculate_gini(parent_data)
    
    # 2. Get weights (what percentage of people went left vs right?)
    total_count = len(parent_data)
    w_left = len(left_child) / total_count
    w_right = len(right_child) / total_count
    
    # 3. Calculate Weighted Gini of the children
    weighted_child_gini = (w_left * calculate_gini(left_child)) + (w_right * calculate_gini(right_child))
    
    # 4. Gain = How much did we reduce impurity?
    return parent_gini - weighted_child_gini

# Convert whole dataset to a list of tuples for the function
all_passengers = list(titanic_data.itertuples())
def calculate_class_split(all_passengers, upper_class):
    # 1. Get Gini of the parent (the whole group before splitting)
    class_gini = calculate_gini(all_passengers)
    
    # 2. Get weights (what percentage of people went left vs right?)
    total_count = len(all_passengers)
    w_left = len(upper_class) / total_count
    w_right = (total_count - len(upper_class)) / total_count
    
    # 3. Calculate Weighted Gini of the 3rd class (the "right" child in this split) and the upper class (the "left" child)
    third_class = [row for row in all_passengers if row.Pclass == 3]
    weighted_second_gini = (w_left * calculate_gini(upper_class)) + (w_right * calculate_gini(third_class))
    # 4. Gain = How much did we reduce impurity?
    return class_gini - weighted_second_gini


# Test the 'Sex' split
gain_sex = calculate_sex_split(all_passengers, females, males)

print(f"Information Gain from splitting by Sex: {gain_sex:.4f}")
print(f"Information Gain from splitting by Class: {calculate_class_split(all_passengers, upper_class):.4f}")
