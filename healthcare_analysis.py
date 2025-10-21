import pandas as pd

# 1. Load Data
df = pd.read_csv('healthcare_dataset.csv')

# 2. Data Cleaning
df = df[df['Age'] > 0]  # Remove age == 0
df = df[df['Cholesterol_Level'] <= 300]  # Remove extreme cholesterol
df = df[df['BMI'] >= 10]  # Remove very low BMI
df.fillna(df.median(numeric_only=True), inplace=True)

# 3. Summary Analysis (by Gender)
print("Average BMI by gender:")
print(df.groupby('Gender')['BMI'].mean(), "\n")

print("Average Cholesterol Level by gender:")
print(df.groupby('Gender')['Cholesterol_Level'].mean(), "\n")

# 4. Correlation Analysis
print("Correlation matrix (numeric columns):")
print(df.corr(numeric_only=True))

# 5. Add Risk Column
df['Risk'] = df.apply(lambda row: 'High' if row['Cholesterol_Level'] > 240 or row['BMI'] > 30 else 'Low', axis=1)
print("Risk level counts:")
print(df['Risk'].value_counts(), "\n")

# 6. Trend Overview by Age
age_stats = df.groupby('Age')[['Cholesterol_Level', 'BMI']].mean()
print("Average Cholesterol and BMI by Age (first 10 age groups):")
print(age_stats.head(10), "\n")

# 7. Outlier Exploration (min/max for key indicators)
print("BMI min, max:", df['BMI'].min(), df['BMI'].max())
print("Cholesterol min, max:", df['Cholesterol_Level'].min(), df['Cholesterol_Level'].max())
print("Age min, max:", df['Age'].min(), df['Age'].max())

# 8. Export cleaned and analyzed data
df.to_csv('healthcare_processed.csv', index=False)
print("Processed data exported to healthcare_processed.csv")
