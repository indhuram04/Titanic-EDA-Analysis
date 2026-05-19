import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder

sns.set(style="whitegrid")

df = pd.read_csv(r"C:\Users\indhu\Downloads\Titanic dataset\Titanic-Dataset.csv")

print("========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFO ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

if 'Cabin' in df.columns:
    df.drop(columns=['Cabin'], inplace=True)

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(df.isnull().sum())

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Embarked', hue='Survived', data=df)
plt.title("Embarked vs Survival")
plt.xlabel("Embarked")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8,4))
sns.boxplot(x=df['Age'])
plt.title("Age Outliers")

plt.figure(figsize=(8,4))
sns.boxplot(x=df['Fare'])
plt.title("Fare Outliers")
plt.show()

df_encoded = df.copy()

label_encoder = LabelEncoder()

df_encoded['Sex'] = label_encoder.fit_transform(df_encoded['Sex'])
df_encoded['Embarked'] = label_encoder.fit_transform(df_encoded['Embarked'])

numeric_df = df_encoded.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.show()

print("\n========== AVERAGE AGE BY GENDER ==========")
print(df.groupby('Sex')['Age'].mean())

print("\n========== AVERAGE FARE BY PASSENGER CLASS ==========")
print(df.groupby('Pclass')['Fare'].mean())

print("\n========== SURVIVAL RATE BY GENDER ==========")
print(df.groupby('Sex')['Survived'].mean())

print("\n========== SURVIVAL RATE BY PASSENGER CLASS ==========")
print(df.groupby('Pclass')['Survived'].mean())

print("\n========== KEY INSIGHTS ==========")

print("1. Female passengers had a higher survival rate than male passengers.")

print("2. First-class passengers had better survival chances.")

print("3. Passenger fare influenced survival probability.")

print("4. Most passengers belonged to third class.")

print("5. Outliers are present in Fare and Age columns.")

print("6. Age, class, and gender are important factors affecting survival.")

print("\n========== CONCLUSION ==========")

print("""
This Exploratory Data Analysis (EDA) project analyzed
the Titanic dataset to identify patterns, trends,
and relationships among variables.

The analysis revealed that gender, passenger class,
age, and fare significantly influenced survival rates.

Visualizations and statistical summaries helped uncover
important insights useful for future predictive modeling.
""")
