### SARVIN MOOSAVI MOGHADDAM - 402102516

#I found this dataset on github, this data is about the warehouse
#I dont have some libraries and also ""I don't have Jupyter Notebook, and due to the situation, I don't have internet to download the kernel. Because of that, I have to write some additional code to compensate for the missing libraries. I also can't plot some figures.


#we import libraries

import pandas as pd
import io
import numpy as np
import matplotlib.pyplot as plt 

#EDA
#Loading the Dataset
df = pd.read_csv("warehouse_messy_data.csv")

#we can observe how many rows and columns do we have
#it has 10 columns such as the name and Id of products, categories of products, prices of them and ...
print(df.shape)

#first 50 rows of our data
print(df.head(50))

#The code selects the Price column from the DataFrame, creates a histogram to show the frequency distribution of prices, divides the price range into 20 equal intervals or bars, and sets the chart title to "Price".
df['Price'].plot(kind='hist', bins=20, title='Price')
plt.gca().spines[['top', 'right',]].set_visible(False)
plt.show()

#It shows us how many non_null cells we have in each columns and the type of data
print(df.info())

#the table that shows us the count, mean, std, max, ...
print(df.describe())

# getting some insights from our data 
# as we know the important columns are price, category, supplier, qunatity and status so we should find some information of them by plotting
print(df['Category'].value_counts())
df['Category'].value_counts().plot.bar(figsize=(30, 10),title='Categories')
plt.show()
print(df['Location'].value_counts())
df['Location'].value_counts().plot.bar(figsize=(15, 6),title='Locations')
plt.show()
print(df['Status'].value_counts())
df['Status'].value_counts().plot.pie(figsize=(15,6), autopct='%1.0f%%',radius=1,ylabel='')
plt.title('Status', y=1.5,fontsize=20)
plt.show()
df['Supplier'].value_counts().plot.pie(autopct='%1.0f%%',radius=1,ylabel='')
plt.title('Supplier', y=1.5,fontsize=20)
plt.show()
df['Quantity'].value_counts().plot.pie(autopct='%1.0f%%',radius=1,ylabel='')
plt.title('Supplier', y=1.5,fontsize=20)
plt.show()

df.plot(kind="scatter", x="Category", y="Price")
plt.show()
df.plot(kind="scatter", x="Supplier", y="Category")
plt.show()

#it helps understand if certain locations have higher clothing prices or if certain suppliers have more expensive items depending on their stock status.
print(df[df['Category']=='CLOTHING'].groupby(['Location'])["Price"].mean())
print(df[df['Status']=='In Stock'].groupby(['Supplier'])["Price"].mean())
print(df[df['Status']=='Out of Stock'].groupby(['Supplier'])["Price"].mean())
print(df[df['Status']=='Low Stock'].groupby(['Supplier'])["Price"].mean())

print("\n" + "="*80)
#Data Cleaning
#one of the most important part is data cleaning. in this part we should drop or replace null cells.
#at first we should find the null cells
print(df.isnull().sum())
print(df[df['Quantity'].isnull() | df['Price'].isnull() | df['Last Restocked'].isnull()].loc[200:250])

#according to the std and the mean of price we should drop the null cells of the price column
df['Price'] = df['Price'].dropna()

#we also have 200 null cells for'Last Restocked' column, we can fill them by the most common date)
mode_date = df['Last Restocked'].mode()[0]
df['Last Restocked'] = df['Last Restocked'].fillna(mode_date)

#we fill null cells by the median and also we have some non_numerical cells, In my opinion all non_numericals are two hundred so we can check it 
def is_numeric(val):
    try:
        float(val)
        return True
    except:
        return False
non_numeric = df[~df['Quantity'].isnull() & ~df['Quantity'].apply(is_numeric)]['Quantity']
if len(non_numeric) == 0:
    print("All values are numeric")
    df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
    
else:
    all_two_hundred = all(str(v).lower().strip() == 'two hundred' for v in non_numeric)
    
    if all_two_hundred:
        print(f"All {len(non_numeric)} non-numeric values are 'two hundred'")
        df['Quantity'] = df['Quantity'].apply(lambda x: 200 if str(x).lower().strip() == 'two hundred' else x)
        df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
        df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
        
    else:
        print("There are non-numeric values other than 'two hundred'")
        print(non_numeric.value_counts())
        df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
        df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())


df['Quantity'] = df['Quantity'].fillna(df['Quantity'].median())
print(df.head(50))
print(df.isnull().sum())
print(df[df['Quantity'].isnull() | df['Price'].isnull() | df['Last Restocked'].isnull()].loc[200:250])
print(df.describe())

print("\n" + "="*80)
#dealing with invalid data

#for this part the date can be wrong for example we don't have more than 12 months.
#we should check date and time
df['Last Restocked'] = pd.to_datetime(df['Last Restocked'], errors='coerce')
invalid_format = df[df['Last Restocked'].isna()]
valid_dates_df = df[df['Last Restocked'].notna()].copy()
valid_dates_df['Year'] = valid_dates_df['Last Restocked'].dt.year
valid_dates_df['Month'] = valid_dates_df['Last Restocked'].dt.month
valid_dates_df['Day'] = valid_dates_df['Last Restocked'].dt.day
year_invalid = valid_dates_df[(valid_dates_df['Year'] < 2020) | (valid_dates_df['Year'] > 2025)]
month_invalid = valid_dates_df[(valid_dates_df['Month'] < 1) | (valid_dates_df['Month'] > 12)]
day_invalid = valid_dates_df[(valid_dates_df['Day'] < 1) | (valid_dates_df['Day'] > 31)]

def is_valid_date(year, month, day):
    try:
        pd.Timestamp(year=int(year), month=int(month), day=int(day))
        return True
    except:
        return False

valid_dates_df['date_exists'] = valid_dates_df.apply(lambda row: is_valid_date(row['Year'], row['Month'], row['Day']), axis=1)

impossible_dates = valid_dates_df[valid_dates_df['date_exists'] == False]

all_invalid_indices = set()

all_invalid_indices.update(invalid_format.index)
all_invalid_indices.update(year_invalid.index)
all_invalid_indices.update(month_invalid.index)
all_invalid_indices.update(day_invalid.index)
all_invalid_indices.update(impossible_dates.index)

print(f"Total invalid rows before dropping: {len(all_invalid_indices)}")
print(f"Original dataset shape: {df.shape}")

df_clean = df.drop(index=all_invalid_indices)

print(f"Shape after dropping invalid dates: {df_clean.shape}")
print(f"Rows removed: {len(all_invalid_indices)}")

df_clean['Last Restocked'] = pd.to_datetime(df_clean['Last Restocked'], errors='coerce')

print(f"\nRemaining nulls in Last Restocked: {df_clean['Last Restocked'].isna().sum()}")

df_final = df_clean.dropna(subset=['Last Restocked'])

print(f"Final shape after dropping all invalid dates: {df_final.shape}")

print(f"\nYear range in cleaned data:")
print(f"Min year: {df_final['Last Restocked'].dt.year.min()}")
print(f"Max year: {df_final['Last Restocked'].dt.year.max()}")

print(f"\nMonth range in cleaned data:")
print(f"Min month: {df_final['Last Restocked'].dt.month.min()}")
print(f"Max month: {df_final['Last Restocked'].dt.month.max()}")

print(f"\nDay range in cleaned data:")
print(f"Min day: {df_final['Last Restocked'].dt.day.min()}")
print(f"Max day: {df_final['Last Restocked'].dt.day.max()}")

df = df_final

print(f"\nFinal dataset ready: {df.shape}")

print("\n" + "="*80)
#dropping outlier data by plotting boxplot

df.boxplot(column=['Price'])
plt.title('Boxplot of Price')
plt.ylabel('Price ($)')
plt.show()

col = ['Price']
Q1 = df[col].quantile(0.2)  
Q4 = df[col].quantile(0.8)  
IQR = Q4 - Q1
df = df[~((df[col] < (Q1 - 1.5 * IQR)) |(df[col] > (Q4 + 1.5 * IQR))).any(axis=1)]
df.boxplot(column=['Price'])
plt.title('Boxplot of Price')
plt.ylabel('Price ($)')
plt.show()
print(df[df.duplicated()].shape)

#for encoding I prefer to encode some columns such as categories, warehouses, location, supplier
print(df['Category'].unique())
print(df['Warehouse'].unique())
print(df['Location'].unique())
print(df['Supplier'].unique())
print(df['Status'].unique())
to_categorical_columns = ['Category','Warehouse','Location','Supplier','Status']
for column in to_categorical_columns:
  df[column] = df[column].astype('category').cat.codes
print(df.head())
to_one_hot_columns = df.select_dtypes(include = "object").columns
for column in to_one_hot_columns:
    encoded_df = pd.get_dummies(df[column])
    df[encoded_df.columns] = encoded_df    
print(df.head())

print("\n" + "="*80)

#normalization
#MANUAL STANDARDIZATION (NO SKLEARN)
print("\n" + "="*80)
print("MANUAL STANDARDIZATION (Without sklearn)")
print("="*80)
def manual_standardize(column):
    """Manual z-score standardization"""
    mean = column.mean()
    std = column.std()
    if std == 0:
        return column
    return (column - mean) / std

#Columns to standardize
standard_scaling_columns = ['Category', 'Warehouse', 'Location', 'Quantity', 'Price', 'Supplier', 'Status']

#Create standardized versions
print("\nStandardizing columns:")
for col in standard_scaling_columns:
    if col in df.columns:
        original_mean = df[col].mean()
        original_std = df[col].std()
        df[f'{col}_Standardized'] = manual_standardize(df[col])
        print(f"\n{col}:")
        print(f"  Before - Mean: {original_mean:.4f}, Std: {original_std:.4f}")
        print(f"  After - Mean: {df[f'{col}_Standardized'].mean():.4f}, Std: {df[f'{col}_Standardized'].std():.4f}")

standardized_df = df[[f'{col}_Standardized' for col in standard_scaling_columns if f'{col}_Standardized' in df.columns]]

print("\n" + "="*80)
print("STANDARDIZED DATA STATISTICS")
print("="*80)
print(standardized_df.describe())
# final data preparation

print("\n" + "="*80)
print("FINAL DATASET SUMMARY")
print("="*80)

# Keep original encoded columns and standardized versions
final_df = df.copy()
print(f"Final dataset shape: {final_df.shape}")
print(f"\nColumn names ({len(final_df.columns)} total):")
for i, col in enumerate(final_df.columns, 1):
    print(f"{i:3}. {col}")
print(f"\nData types:")
print(final_df.dtypes.value_counts())
print(f"\nMissing values in final dataset:")
print(final_df.isnull().sum().sum())
print("\n" + "="*80)
print("PREPROCESSING COMPLETE!")
print("="*80)
#correlation

# Select only numeric columns
numeric_df = df.select_dtypes(include=[np.number])

# Now calculate correlation
corr = numeric_df.corr()
print(corr)
corr.style.background_gradient(cmap='coolwarm')
corr_matrix = df.select_dtypes(include=[np.number]).corr()

plt.figure(figsize=(12, 10))
plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
plt.colorbar(label='Correlation Coefficient')
plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=45, ha='right')
plt.yticks(range(len(corr_matrix.columns)), corr_matrix.columns)

for i in range(len(corr_matrix.columns)):
    for j in range(len(corr_matrix.columns)):
        plt.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                ha="center", va="center", fontsize=8)

plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("Correlation matrix saved as 'correlation_matrix.png'")
plt.show()
print("\n" + "="*80)

#features
df['Price_per_Status'] = df['Price'] / df['Status']
df['Price_per_Quantity'] = df['Price'] / df['Quantity']
df['Price_x_Quantity'] = df['Price'] * df['Quantity']
df['Price_x_Status'] = df['Price'] * df['Status']
df['Quantity_per_Status'] = df['Quantity'] / df['Status']
print("New interaction features created:")
print(f"Price_per_Status: Price divided by Status code")
print(f"Price_per_Quantity: Price divided by Quantity")
print(f"Price_x_Quantity: Price multiplied by Quantity")
print(f"Price_x_Status: Price multiplied by Status code")
print(f"Quantity_per_Status: Quantity divided by Status code")

print("\nFirst 5 rows of new features:")
print(df[['Price', 'Status', 'Quantity', 'Price_per_Status', 'Price_per_Quantity']].head())

# When is feature engineering a nice-to-have option, and when is it a must-have?
'''
Feature engineering is a must-have when your raw data contains non-numerical types like dates or categories that models cannot process directly, when you have missing values that need indicators, and when using linear models that cannot capture non-linear relationships or interactions without explicit engineered features. 
It becomes nice-to-have when working with tree-based models like Random Forest or XGBoost that can automatically handle non-linear patterns and interactions, or when your data is already numerical and the model performs adequately without additional transformations, making feature engineering an optional performance booster rather than a requirement.
'''