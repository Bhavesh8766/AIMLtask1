import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer # Missing values ke liye

try:
    df = pd.read_csv('titanic.csv')
    print("--- Initial Data Info ---")
    df.info()
except FileNotFoundError:
    print("Error: 'titanic.csv' file nahi mila. Kripya dataset download karein.")
    exit()

# Dropping 'PassengerId', 'Name', 'Ticket' jaisi unneeded columns
df.drop(['PassengerId', 'Name', 'Ticket', 'Fare'], axis=1, inplace=True)

# 'Cabin' me bahut saare missing values hai, isliye ise drop karte hain
df.drop('Cabin', axis=1, inplace=True)

# a) Age (Numerical): Median se Impute karna
imputer_median = SimpleImputer(strategy='median')
df['Age'] = imputer_median.fit_transform(df[['Age']])

# b) Embarked (Categorical): Mode se Impute karna
imputer_mode = SimpleImputer(strategy='most_frequent')
df['Embarked'] = imputer_mode.fit_transform(df[['Embarked']])[:, 0] # [:, 0] array ko flatten karta hai

print("\n--- Missing Values Handled ---")
print(df.isnull().sum()) # Ab koi missing value nahi hona chahiye




# a) Sex (Binary) ko Label Encoding se handle karein
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# b) Embarked (Multi-Categorical) ko One-Hot Encoding se handle karein
# drop_first=True se multicollinearity se bachav hota hai
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

print("\n--- Data after Encoding ---")
print(df.head())

plt.figure(figsize=(10, 6))
sns.boxplot(df['Age'])
plt.title('Age Distribution with Outliers')
plt.show()

# IQR method ka upyog 'Age' ke outliers ko hatane ke liye
Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Outliers ko hata dein
df_clean = df[(df['Age'] >= lower_bound) & (df['Age'] <= upper_bound)]

print(f"\n--- Outlier Removal Stats ---")
print(f"Original Rows: {len(df)}, Rows after removal: {len(df_clean)}")

# 'Age' aur 'Parch'/'SibSp' jaise numerical features ko scale karein
numerical_cols = ['Age', 'SibSp', 'Parch']
scaler = StandardScaler()

# Fit aur Transform karein
df_clean[numerical_cols] = scaler.fit_transform(df_clean[numerical_cols])

print("\n--- Final Cleaned & Scaled Data ---")
print(df_clean.head())
print("Preprocessing complete!")