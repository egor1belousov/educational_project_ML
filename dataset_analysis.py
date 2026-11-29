import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

#csv to DataFrame
dataset = pd.read_csv('./cars_dataset.csv')


#data about dataframe to txt file
def write_data_about_ds():
    with open('dataset_data.txt', "w", encoding="utf-8") as data:
        data.write(f'------------------ABOUT DATASET------------------\n\n'
                f'First strings:\n{dataset.iloc[:3,:].to_string(index=False)}\n\n'
                f'Last strings:\n{dataset.iloc[-3:, :].to_string(index=False)}\n\n')
        dataset.info(buf=data)

        misssed_values(data)

        duplications = dataset.duplicated(keep=False).sum()
        data.write(f'\n\nDuplicates found: '
                   f'{duplications}.'
                   f' It`s {duplications/len(dataset)*100}%')
        if duplications != 0:
            dataset.drop_duplicates(keep='first', inplace=True)
            dataset.reset_index(drop=True, inplace=True)
            dataset.to_csv('cars_dataset.csv', index=False)

        price_analysis(data)

        data.write('\n\n================= Outliers analysis =================\n')
        for index in range(len(dataset.iloc[0, :])):
            if str(dataset.iloc[:, index].dtype) in 'float64 int32 int64':
                data.write(f'------------------------{dataset.iloc[:, index].name}------------------------\n')
                outliers(dataset.iloc[:, index], data)


    graphics()


#all about missing values
def misssed_values(data):
    series_missed_values = dataset.isna().mean() * 100 # Series with missing values
    data.write(f'\n\nMissed values:\n{series_missed_values}')

    #heatmap
    plt.figure(figsize=(15, 8))
    sns.heatmap(dataset.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title('Heat map of missing values (yellow strip is NaN)', fontsize=14)
    plt.tight_layout()
    plt.savefig('graphics/about_data/missing_values.png')

    #work with missed values and rewrite df
    for index in range(len(series_missed_values)):

        if series_missed_values.iloc[index] < 5 and series_missed_values.iloc[index] != 0:

            if dataset.iloc[:, index].dtype in 'str object category':
                dataset.iloc[:, index] = dataset.iloc[:, index].fillna(dataset.iloc[:, index].mode()[0])
            elif dataset.iloc[:, index].dtype in 'int64 int32 float64':
                dataset.iloc[:, index] = dataset.iloc[:, index].fillna(dataset.iloc[:, index].mean())

        elif series_missed_values.iloc[index] <= 20 and series_missed_values.iloc[index] != 0:

            if dataset.iloc[:, index].dtype in 'str object category':
                dataset.iloc[:, index] = dataset.iloc[:, index].fillna(dataset.iloc[:, index].mode()[0])
            elif dataset.iloc[:, index].dtype in 'int64 int32 float64':
                dataset.iloc[:, index] = dataset.iloc[:, index].fillna(dataset.iloc[:, index].median())

        elif series_missed_values.iloc[index] > 20 and series_missed_values.iloc[index] != 0:
            solution = input(f'May be delete index={index}, name={dataset.iloc[:, index].name}? Because we have a lot of missing values.\n'
                             f'Press "y" or "n"')
            match solution:
                case 'y': dataset.drop(dataset.iloc[:, index].name, axis=1, inplace=True)
                case 'n': print(f'Ok, {dataset.iloc[:, index].name} in safe')
                case _: solution = input('Press "y" or "n"')

    dataset.reset_index(drop=True, inplace=True)
    dataset.to_csv('cars_dataset.csv', index=False)


#work with outliers
def outliers(series, data):
    #create boxplot
    plt.figure(figsize=(10, 5))
    series.plot.box()
    plt.title(f'Boxplot')
    plt.ylabel('Value')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(f'./graphics/boxplots_IQR/boxplot_{series.name}.png', dpi=300)
    plt.close()

    #determine outliers with IQR
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5*IQR
    upper = Q3 + 1.5*IQR

    outliers = series[(series < lower) | (series > upper)]

    data.write(f'Percentile 1 = {Q1}\n'
               f'Percentile 3 = {Q3}\n'
               f'IQR (width of the central box) = {IQR}\n'
               f'Lower limit = {lower}\n'
               f'Upper limit = {upper}\n'
               f'OUTLIERS:\n{outliers}\n\n')



#draw graphics and save it in new file
def graphics():
    sns.set_theme(style="whitegrid")

    #histogram for price
    plt.figure(figsize=(10, 6))
    sns.histplot(dataset['Price'], bins=50, kde=True, color='skyblue')
    plt.title('Prices for cars', fontsize=14)
    plt.xlabel('Price (rub)', fontsize=12)
    plt.ylabel('Count of cars', fontsize=12)
    plt.ticklabel_format(style='plain', axis='x')
    plt.tight_layout()
    plt.savefig('./graphics/about_data/histogram_price.png', dpi=300)
    plt.close()

    #barplot for marks
    plt.figure(figsize=(10, 6))
    top_marks = dataset['mark'].value_counts().head(10).index
    sns.countplot(
        y='mark',
        data=dataset[dataset['mark'].isin(top_marks)],
        order=top_marks,
        hue='mark',
        palette='viridis',
        legend=False
    )
    plt.title('10 most popular car marks', fontsize=14)
    plt.xlabel('Count of ads', fontsize=12)
    plt.ylabel('Mark', fontsize=12)
    plt.tight_layout()
    plt.savefig('./graphics/about_data/barplot_marks.png', dpi=300)
    plt.close()

    #scatter
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='Mileage', y='Price', data=dataset, alpha=0.3, color='coral')
    plt.title('Dependence of the car price on mileage', fontsize=14)
    plt.xlabel('Mileage (km)', fontsize=12)
    plt.ylabel('Price (rub)', fontsize=12)
    plt.ticklabel_format(style='plain', axis='both')
    plt.tight_layout()
    plt.savefig('./graphics/about_data/scatter_mileage_price.png', dpi=300)
    plt.close()

    #correlation_matrix
    plt.figure(figsize=(12, 10))
    numeric_cols = dataset.select_dtypes(include=['number']).columns
    corr_matrix = dataset[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', linewidths=0.5, fmt=".2f")
    plt.title('Correlation matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig('./graphics/about_data/correlation_matrix.png', dpi=300)
    plt.close()


#price analysis with NumPy
def price_analysis(data):
    price_array = dataset['Price'].dropna().to_numpy()
    data.write(f'\n\n================== Price Analysis =================='
               f'\nMean value: {np.mean(price_array)}'
               f'\nMin value: {np.min(price_array)}'
               f'\nMax value: {np.max(price_array)}'
               f'\nStandard deviation: {np.std(price_array)}'
               f'\nMedian: {np.median(price_array)}'
               f'\n=====================================================')