# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee
# AIM:
# To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

# Equipments Required:
Hardware – PCs
Anaconda – Python 3.7 Installation / Jupyter notebook
# Algorithm
Import the libraries and read the data frame using pandas.
Calculate the null values present in the dataset and apply label encoder.
Determine test and training data set and apply decison tree regression in dataset.
calculate Mean square error,data prediction and r2.
# Program:
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
# Developed by: SHARIKA R
# RegisterNumber: 212223230204

# Import libraries
```
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
```
# Load the data
```
df = pd.read_csv('Salary.csv')
```
# Display the data
```
print("Salary Data:")

print(df)
print()
```
# Prepare data
```
X = df[['Level']]  # Feature (Level)
y = df['Salary']    # Target (Salary)
```
# Create and train the model
```
model = DecisionTreeRegressor()
model.fit(X, y)
```
# Make predictions for all levels
```
predictions = model.predict(X)
```
# Show predictions
```
print("Actual vs Predicted Salaries:")
for i in range(len(df)):
    print(f"Level {df.iloc[i]['Level']}: Actual=${df.iloc[i]['Salary']}, Predicted=${int(predictions[i])}")
```
# Calculate accuracy (R² score)
```
accuracy = model.score(X, y)
print(f"\nModel Accuracy (R² Score): {accuracy:.2f}")
```
# Predict salary for a new level
```
new_level = [[6.5]]
predicted_salary = model.predict(new_level)
print(f"\nPredicted Salary for Level 6.5: ${int(predicted_salary[0])}")
```
# Simple visualization
```
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='blue', label='Actual Data', s=100)
plt.plot(X, predictions, color='red', label='Decision Tree Predictions', linewidth=2)
plt.xlabel('Level')
plt.ylabel('Salary ($)')
plt.title('Salary Prediction using Decision Tree')
plt.legend()
plt.grid(True)
plt.show()
```
# Output:
<img width="417" height="302" alt="image" src="https://github.com/user-attachments/assets/208f3b0e-de82-4b85-9055-77c54be60440" />

# Actual vs Predicted :
<img width="520" height="283" alt="image" src="https://github.com/user-attachments/assets/15274433-5f02-4153-bc34-bd0fe0d3e8a2" />

# Accuracy :
<img width="442" height="80" alt="image" src="https://github.com/user-attachments/assets/70ad0746-8ef7-4fb3-bae7-690f683b91d8" />

# Decision Tree :
<img width="957" height="626" alt="image" src="https://github.com/user-attachments/assets/12e891eb-2f0e-448d-a38b-35d78de8f74f" />

# Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
