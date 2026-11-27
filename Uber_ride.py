
# ==============================================================
#                 UBER RIDE DATA ANALYSIS PROJECT
# ==============================================================


# 1. IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 5)


# 2. LOAD THE DATASET

df = pd.read_csv('UberDataset.csv')

print("DATASET LOADED SUCCESSFULLY")
print(df.head())


# 3. UNDERSTANDING THE DATASET

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nLAST FIVE ROWS")
print(df.tail())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET SIZE")
print(df.size)

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe(include='all'))

print("\nCOLUMN NAMES")
print(df.columns)

print("\nDATA TYPES")
print(df.dtypes)


# 4. PANDAS SERIES AND DATAFRAME

series_data = [10, 20, 30, 40, 50]
series = pd.Series(series_data)

print("\nPANDAS SERIES")
print(series)

student_data = {
    'Name': ['Arun', 'Bala', 'Kavi'],
    'Age': [18, 19, 18],
    'Department': ['CSE', 'ECE', 'IT']
}

student_df = pd.DataFrame(student_data)

print("\nPANDAS DATAFRAME")
print(student_df)


# 5. SELECTING AND FILTERING DATA

print("\nSINGLE COLUMN")
print(df['MILES*'])

print("\nMULTIPLE COLUMNS")
print(df[['START*', 'STOP*', 'MILES*']])

print("\nUSING LOC")
print(df.loc[0:5, ['START*', 'STOP*', 'MILES*']])

print("\nUSING ILOC")
print(df.iloc[0:5, 0:4])

print("\nBUSINESS RIDES")
print(df[df['CATEGORY*'] == 'Business'])

print("\nRIDES GREATER THAN 10 MILES")
print(df[df['MILES*'] > 10])

print("\nBUSINESS RIDES GREATER THAN 10 MILES")
print(
    df[
        (df['CATEGORY*'] == 'Business') &
        (df['MILES*'] > 10)
    ]
)


# 6. DATA CLEANING

print("\nMISSING VALUES")
print(df.isnull().sum())

missing_percentage = (df.isnull().sum() / len(df)) * 100

print("\nMISSING VALUE PERCENTAGE")
print(missing_percentage)

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

# Convert date columns
df['START_DATE*'] = pd.to_datetime(
    df['START_DATE*'], errors='coerce'
)

df['END_DATE*'] = pd.to_datetime(
    df['END_DATE*'], errors='coerce'
)

# Convert miles into numeric values
df['MILES*'] = pd.to_numeric(
    df['MILES*'], errors='coerce'
)

# Fill missing categorical values
for column in ['PURPOSE*', 'CATEGORY*', 'START*', 'STOP*']:
    df[column] = df[column].fillna('Unknown')

# Remove rows with invalid essential values
df.dropna(
    subset=['START_DATE*', 'END_DATE*', 'MILES*'],
    inplace=True
)

# Remove invalid negative distances and durations
df = df[
    (df['MILES*'] >= 0) &
    (df['END_DATE*'] >= df['START_DATE*'])
].copy()

df.reset_index(drop=True, inplace=True)

print("\nDATA AFTER CLEANING")
print(df.isnull().sum())


# 7. CLEANING LOCATION NAMES

df['START*'] = df['START*'].astype(str).str.strip()
df['STOP*'] = df['STOP*'].astype(str).str.strip()

# Correct known spelling variations
df['START*'] = df['START*'].replace({
    'Karachi.': 'Karachi'
})

df['STOP*'] = df['STOP*'].replace({
    'Karachi.': 'Karachi'
})

print("\nUNIQUE STARTING LOCATIONS")
print(df['START*'].unique())


# 8. FEATURE ENGINEERING

df['DATE'] = df['START_DATE*'].dt.date

df['TIME'] = df['START_DATE*'].dt.time

df['HOUR'] = df['START_DATE*'].dt.hour

df['MONTH'] = df['START_DATE*'].dt.month

df['DAY'] = df['START_DATE*'].dt.day

df['WEEKDAY'] = df['START_DATE*'].dt.day_name()

df['MONTH_NAME'] = df['START_DATE*'].dt.month_name()

# Calculate duration in minutes
df['MINUTES'] = (
    df['END_DATE*'] - df['START_DATE*']
).dt.total_seconds() / 60

print("\nDATA WITH NEW FEATURES")
print(df.head())


# 9. CATEGORIZING TIME OF DAY

def day_night(hour):

    if 5 <= hour <= 11:
        return 'Morning'

    elif 12 <= hour <= 16:
        return 'Afternoon'

    elif 17 <= hour <= 20:
        return 'Evening'

    else:
        return 'Night'


df['DAY-NIGHT'] = df['HOUR'].apply(day_night)

print("\nTIME OF DAY")
print(df[['HOUR', 'DAY-NIGHT']].head())


# 10. UNIQUE VALUES AND CATEGORICAL ANALYSIS

object_columns = df.select_dtypes(include='object')

print("\nOBJECT COLUMNS")
print(object_columns.columns)

for column in object_columns.columns:

    print("\nCOLUMN:", column)

    print("UNIQUE VALUES:", df[column].nunique())

    print(df[column].value_counts())


# 11. OUTLIER DETECTION USING IQR

print("\nMILES STATISTICAL SUMMARY")
print(df['MILES*'].describe())

Q1 = df['MILES*'].quantile(0.25)

Q3 = df['MILES*'].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df[
    (df['MILES*'] < lower_limit) |
    (df['MILES*'] > upper_limit)
]

print("\nNUMBER OF OUTLIERS:", len(outliers))

plt.figure()
sns.boxplot(x=df['MILES*'])
plt.title('Outlier Detection in Miles')
plt.show()


# 12. GROUPBY AND AGGREGATION

print("\nTOTAL RIDES BY CATEGORY")
print(df.groupby('CATEGORY*').size())

print("\nTOTAL MILES BY CATEGORY")
print(df.groupby('CATEGORY*')['MILES*'].sum())

print("\nAVERAGE MILES BY CATEGORY")
print(df.groupby('CATEGORY*')['MILES*'].mean())

print("\nAVERAGE MILES BY PURPOSE")
print(df.groupby('PURPOSE*')['MILES*'].mean())

print("\nRIDES BY TIME OF DAY")
print(df.groupby('DAY-NIGHT').size())

print("\nAVERAGE DURATION BY CATEGORY")
print(df.groupby('CATEGORY*')['MINUTES'].mean())

print("\nMULTIPLE AGGREGATIONS BY PURPOSE")
print(
    df.groupby('PURPOSE*')['MILES*'].agg(
        ['count', 'sum', 'mean', 'min', 'max']
    )
)


# 13. TOP STARTING LOCATIONS

top_starts = df['START*'].value_counts().head(10)

print("\nTOP 10 STARTING LOCATIONS")
print(top_starts)

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    x=top_starts.index,
    y=top_starts.values,
    errorbar=None
)

plt.title('Top 10 Uber Starting Locations')
plt.xlabel('Starting Location')
plt.ylabel('Number of Rides')
plt.xticks(rotation=45)

for container in ax.containers:
    ax.bar_label(container, padding=3)

plt.tight_layout()
plt.show()


# 14. RIDES BY CATEGORY AND PURPOSE

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.countplot(
    data=df,
    x='CATEGORY*',
    ax=axes[0]
)

axes[0].set_title('Rides by Category')

sns.countplot(
    data=df,
    x='PURPOSE*',
    order=df['PURPOSE*'].value_counts().index,
    ax=axes[1]
)

axes[1].set_title('Rides by Purpose')
axes[1].tick_params(axis='x', rotation=90)

plt.tight_layout()
plt.show()


# 15. RIDES BY TIME OF DAY

time_order = ['Morning', 'Afternoon', 'Evening', 'Night']

plt.figure()

sns.countplot(
    data=df,
    x='DAY-NIGHT',
    order=time_order
)

plt.title('Uber Rides by Time of Day')
plt.xlabel('Time of Day')
plt.ylabel('Number of Rides')
plt.show()


# CATEGORY VERSUS TIME OF DAY

plt.figure()

sns.countplot(
    data=df,
    x='DAY-NIGHT',
    hue='CATEGORY*',
    order=time_order
)

plt.title('Ride Category by Time of Day')
plt.show()


# 16. HISTOGRAMS

plt.figure()

sns.histplot(
    data=df,
    x='DAY-NIGHT',
    hue='CATEGORY*',
    multiple='stack'
)

plt.title('Stacked Histogram')
plt.show()


plt.figure()

sns.histplot(
    data=df,
    x='DAY-NIGHT',
    hue='CATEGORY*',
    multiple='fill'
)

plt.title('Normalized Histogram')
plt.show()


plt.figure()

sns.histplot(
    data=df,
    x='DAY-NIGHT',
    hue='CATEGORY*',
    multiple='layer'
)

plt.title('Layered Histogram')
plt.show()


# 17. PIE CHARTS

category_counts = df['CATEGORY*'].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    category_counts,
    labels=category_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title('Ride Distribution by Category')
plt.show()


# EXPLODED PIE CHART

plt.figure(figsize=(7, 7))

explode = [0.1] + [0] * (len(category_counts) - 1)

plt.pie(
    category_counts,
    labels=category_counts.index,
    autopct='%1.1f%%',
    explode=explode,
    startangle=90
)

plt.title('Exploded Category Pie Chart')
plt.show()


# 18. BOXPLOTS

plt.figure()

sns.boxplot(
    data=df,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order
)

plt.title('Miles by Time of Day')
plt.show()


# BOXPLOT WITH CATEGORY

plt.figure()

sns.boxplot(
    data=df,
    x='DAY-NIGHT',
    y='MILES*',
    hue='CATEGORY*',
    order=time_order
)

plt.title('Miles by Time of Day and Category')
plt.show()


# BOXPLOT WITH SWARMPLOT

sample_df = df.sample(
    min(300, len(df)),
    random_state=42
)

plt.figure()

sns.boxplot(
    data=sample_df,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order
)

sns.swarmplot(
    data=sample_df,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order,
    color='black',
    size=3
)

plt.title('Boxplot with Swarmplot')
plt.show()


# BOXPLOT WITH LOG SCALE

positive_miles = df[df['MILES*'] > 0]

plt.figure()

sns.boxplot(
    data=positive_miles,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order
)

plt.yscale('log')

plt.title('Miles by Time of Day - Log Scale')
plt.show()


# FACETGRID BOXPLOT

g = sns.FacetGrid(
    df,
    col='CATEGORY*',
    height=5
)

g.map_dataframe(
    sns.boxplot,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order
)

g.set_axis_labels('Time of Day', 'Miles')
plt.show()


# 19. VIOLIN PLOTS

plt.figure(figsize=(12, 5))

sns.violinplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    density_norm='width'
)

plt.title('Miles by Ride Purpose')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure()

sns.violinplot(
    data=df,
    x='DAY-NIGHT',
    y='MILES*',
    order=time_order
)

plt.title('Miles by Time of Day')
plt.show()


plt.figure(figsize=(12, 5))

sns.violinplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    hue='CATEGORY*',
    density_norm='width'
)

plt.title('Miles by Purpose and Category')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 20. BARPLOTS AND COUNTPLOTS

# Total miles by purpose
plt.figure(figsize=(12, 5))

sns.barplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    estimator='sum',
    errorbar=None
)

plt.title('Total Miles by Purpose')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Average miles by purpose
plt.figure(figsize=(12, 5))

sns.barplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    errorbar=None
)

plt.title('Average Miles by Purpose')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# Median miles by purpose
median_miles = df.groupby('PURPOSE*')['MILES*'].median()

print("\nMEDIAN MILES BY PURPOSE")
print(median_miles)


# Sum miles by purpose
sum_miles = df.groupby('PURPOSE*')['MILES*'].sum()

sum_miles = sum_miles.sort_values(ascending=False)

print("\nTOTAL MILES BY PURPOSE")
print(sum_miles)


# ANNOTATED BARPLOT

plt.figure(figsize=(12, 5))

ax = sns.barplot(
    x=sum_miles.index,
    y=sum_miles.values,
    errorbar=None
)

for container in ax.containers:
    ax.bar_label(container, padding=3)

plt.title('Total Miles by Purpose')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# AVERAGE MILES BY PURPOSE AND TIME OF DAY

plt.figure(figsize=(12, 5))

sns.barplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    hue='DAY-NIGHT',
    errorbar=None
)

plt.title('Average Miles by Purpose and Time of Day')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 21. SCATTERPLOTS AND REGRESSION ANALYSIS

plt.figure()

sns.scatterplot(
    data=df,
    x='HOUR',
    y='MILES*',
    hue='CATEGORY*'
)

plt.title('Hour versus Miles')
plt.show()


# REGRESSION PLOT

plt.figure()

sns.regplot(
    data=df,
    x='HOUR',
    y='MILES*'
)

plt.title('Regression Analysis: Hour versus Miles')
plt.show()


# FACETGRID SCATTERPLOT

g = sns.FacetGrid(
    df,
    col='CATEGORY*',
    height=5
)

g.map_dataframe(
    sns.scatterplot,
    x='HOUR',
    y='MILES*'
)

plt.show()


# SCATTERPLOT WITH DURATION AS SIZE

plt.figure()

sns.scatterplot(
    data=df,
    x='HOUR',
    y='MILES*',
    size='MINUTES',
    hue='CATEGORY*',
    sizes=(20, 200)
)

plt.title('Hour, Miles and Ride Duration')
plt.show()


# HOURLY RIDE SUMMARY

hour_summary = df.groupby('HOUR').agg(
    RIDE_COUNT=('MILES*', 'count'),
    AVERAGE_MILES=('MILES*', 'mean'),
    MEDIAN_MILES=('MILES*', 'median'),
    TOTAL_MILES=('MILES*', 'sum'),
    AVERAGE_DURATION=('MINUTES', 'mean')
)

print("\nHOURLY RIDE SUMMARY")
print(hour_summary)


# 22. ROUND-TRIP ANALYSIS

def round_trip(row):

    if row['START*'] == row['STOP*']:
        return 'Yes'

    else:
        return 'No'


df['ROUND_TRIP'] = df.apply(
    round_trip,
    axis=1
)

print("\nROUND TRIP COUNTS")
print(df['ROUND_TRIP'].value_counts())


# ROUND-TRIP COUNTPLOT

plt.figure()

sns.countplot(
    data=df,
    x='ROUND_TRIP'
)

plt.title('Round Trip versus One Way Rides')
plt.show()


# ROUND-TRIP PIE CHART

round_counts = df['ROUND_TRIP'].value_counts()

plt.figure(figsize=(7, 7))

plt.pie(
    round_counts,
    labels=round_counts.index,
    autopct='%1.1f%%',
    startangle=90
)

plt.title('Round Trip Proportion')
plt.show()


# MONTHLY ROUND-TRIP ANALYSIS

monthly_round_trip = df.groupby(
    ['MONTH_NAME', 'ROUND_TRIP']
).size().reset_index(name='TOTAL_RIDES')

print("\nMONTHLY ROUND TRIP ANALYSIS")
print(monthly_round_trip)


# 23. MONTHLY RIDE DISTRIBUTION

month_order = [
    'January', 'February', 'March', 'April',
    'May', 'June', 'July', 'August',
    'September', 'October', 'November', 'December'
]

plt.figure(figsize=(12, 5))

sns.countplot(
    data=df,
    x='MONTH_NAME',
    order=month_order
)

plt.title('Number of Rides by Month')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# TOTAL MILES BY MONTH

monthly_miles = df.groupby(
    'MONTH_NAME'
)['MILES*'].sum().reindex(month_order)

print("\nTOTAL MILES BY MONTH")
print(monthly_miles)

plt.figure(figsize=(12, 5))

monthly_miles.plot(kind='bar')

plt.title('Total Miles Travelled Each Month')
plt.xlabel('Month')
plt.ylabel('Total Miles')

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 24. WEEKDAY AND WEEKEND ANALYSIS

weekday_order = [
    'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday', 'Sunday'
]

plt.figure(figsize=(12, 5))

sns.countplot(
    data=df,
    x='WEEKDAY',
    order=weekday_order
)

plt.title('Rides by Weekday')
plt.xticks(rotation=45)
plt.show()


# CLASSIFY WEEKDAY AND WEEKEND

df['DAY_TYPE'] = df['WEEKDAY'].apply(
    lambda day: 'Weekend'
    if day in ['Saturday', 'Sunday']
    else 'Weekday'
)

plt.figure()

sns.countplot(
    data=df,
    x='DAY_TYPE',
    order=['Weekday', 'Weekend']
)

plt.title('Weekday versus Weekend Rides')
plt.show()


# WEEKDAY/WEEKEND VERSUS CATEGORY

weekday_category = df.groupby(
    ['DAY_TYPE', 'CATEGORY*']
).size().reset_index(name='TOTAL_RIDES')

print("\nWEEKDAY AND WEEKEND BY CATEGORY")
print(weekday_category)

plt.figure()

sns.barplot(
    data=weekday_category,
    x='DAY_TYPE',
    y='TOTAL_RIDES',
    hue='CATEGORY*',
    errorbar=None
)

plt.title('Weekday and Weekend Rides by Category')
plt.show()


# AVERAGE RIDES PER WEEKDAY

daily_rides = df.groupby('DATE').size().reset_index(
    name='TOTAL_RIDES'
)

daily_rides['WEEKDAY'] = pd.to_datetime(
    daily_rides['DATE']
).dt.day_name()

average_rides = daily_rides.groupby(
    'WEEKDAY'
)['TOTAL_RIDES'].mean().reindex(weekday_order)

print("\nAVERAGE RIDES PER WEEKDAY")
print(average_rides)

plt.figure()

sns.barplot(
    x=average_rides.index,
    y=average_rides.values,
    errorbar=None
)

plt.title('Average Rides per Weekday')
plt.ylabel('Average Number of Rides')
plt.xticks(rotation=45)
plt.show()


# 25. PEAK RIDE HOURS

hour_counts = df['HOUR'].value_counts().sort_index()

print("\nRIDE COUNTS BY HOUR")
print(hour_counts)

plt.figure(figsize=(12, 5))

sns.barplot(
    x=hour_counts.index,
    y=hour_counts.values,
    errorbar=None
)

plt.title('Number of Rides by Hour')
plt.xlabel('Hour')
plt.ylabel('Number of Rides')
plt.show()


# TOP FIVE BUSIEST HOURS

busiest_hours = hour_counts.sort_values(
    ascending=False
)

print("\nTOP FIVE BUSIEST HOURS")
print(busiest_hours.head(5))

top_hours = busiest_hours.head(5)

plt.figure()

ax = sns.barplot(
    x=top_hours.index,
    y=top_hours.values,
    errorbar=None
)

for container in ax.containers:
    ax.bar_label(container, padding=3)

plt.title('Top 5 Busiest Hours')
plt.xlabel('Hour')
plt.ylabel('Number of Rides')
plt.show()


# 26. TOTAL MILES BY CATEGORY

category_miles = df.groupby(
    'CATEGORY*'
)['MILES*'].sum()

print("\nTOTAL MILES BY CATEGORY")
print(category_miles)

plt.figure()

category_miles.plot(kind='bar')

plt.title('Total Miles by Category')
plt.xlabel('Category')
plt.ylabel('Total Miles')
plt.show()


# 27. AVERAGE MILES BY TIME OF DAY

average_miles_time = df.groupby(
    'DAY-NIGHT'
)['MILES*'].mean().reindex(time_order)

print("\nAVERAGE MILES BY TIME OF DAY")
print(average_miles_time)

plt.figure()

average_miles_time.plot(kind='bar')

plt.title('Average Miles by Time of Day')
plt.xlabel('Time of Day')
plt.ylabel('Average Miles')
plt.show()


# 28. SAME STARTING AND STOPPING LOCATIONS

same_location = df[
    df['START*'] == df['STOP*']
]

print("\nSAME LOCATION RIDES")
print(same_location.head())

print(
    "\nNUMBER OF SAME LOCATION RIDES:",
    len(same_location)
)

print(
    "\nAVERAGE MILES:",
    same_location['MILES*'].mean()
)


# 29. PURPOSE WITH HIGHEST AVERAGE DURATION

purpose_duration = df.groupby(
    'PURPOSE*'
)['MINUTES'].mean().dropna()

purpose_duration = purpose_duration.sort_values(
    ascending=False
)

print("\nAVERAGE DURATION BY PURPOSE")
print(purpose_duration)

if not purpose_duration.empty:

    print(
        "\nPURPOSE WITH HIGHEST AVERAGE DURATION:",
        purpose_duration.idxmax()
    )

    print(
        "HIGHEST AVERAGE DURATION:",
        purpose_duration.max(),
        "minutes"
    )


# 30. MOST COMMON STARTING AND STOPPING LOCATION PAIRS

location_pairs = df.groupby(
    ['START*', 'STOP*']
).size().reset_index(name='TOTAL_TRIPS')

location_pairs = location_pairs[
    (location_pairs['START*'].str.lower() != 'unknown') &
    (location_pairs['STOP*'].str.lower() != 'unknown')
]

location_pairs = location_pairs.sort_values(
    by='TOTAL_TRIPS',
    ascending=False
)

print("\nTOP 10 LOCATION PAIRS")
print(location_pairs.head(10))


# 31. TOP ROUND-TRIP STARTING LOCATIONS

round_trip_locations = df[
    df['ROUND_TRIP'] == 'Yes'
]

top_round_trip_locations = (
    round_trip_locations.groupby('START*')
    .size()
    .sort_values(ascending=False)
)

print("\nTOP ROUND-TRIP STARTING LOCATIONS")
print(top_round_trip_locations.head(10))

plt.figure(figsize=(12, 5))

top_locations = top_round_trip_locations.head(10)

if not top_locations.empty:

    sns.barplot(
        x=top_locations.index,
        y=top_locations.values,
        errorbar=None
    )

    plt.title('Top Round Trip Starting Locations')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# 32. AVERAGE TIME GAP BETWEEN CONSECUTIVE RIDES

df = df.sort_values('START_DATE*').copy()

df['PREVIOUS_END'] = df.groupby(
    'DATE'
)['END_DATE*'].shift(1)

df['TIME_GAP'] = (
    df['START_DATE*'] - df['PREVIOUS_END']
).dt.total_seconds() / 60

print("\nTIME GAP BETWEEN RIDES")

print(
    df[
        ['DATE', 'START_DATE*', 'END_DATE*',
         'PREVIOUS_END', 'TIME_GAP']
    ].head(15)
)

valid_gaps = df.loc[
    df['TIME_GAP'] >= 0,
    'TIME_GAP'
]

print(
    "\nAVERAGE TIME GAP:",
    valid_gaps.mean(),
    "minutes"
)


# 33. ADDITIONAL DURATION ANALYSIS

duration_summary = df.groupby('PURPOSE*').agg(
    MIN_DURATION=('MINUTES', 'min'),
    MAX_DURATION=('MINUTES', 'max'),
    AVG_DURATION=('MINUTES', 'mean')
)

print("\nDURATION SUMMARY BY PURPOSE")
print(duration_summary)


# DURATION VERSUS MILES

plt.figure()

sns.lineplot(
    data=df.sort_values('MINUTES'),
    x='MINUTES',
    y='MILES*'
)

plt.title('Ride Duration versus Miles')
plt.xlabel('Duration in Minutes')
plt.ylabel('Miles')
plt.show()


# MILES AND DURATION BY PURPOSE

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.boxplot(
    data=df,
    x='PURPOSE*',
    y='MILES*',
    ax=axes[0]
)

axes[0].set_title('Miles by Purpose')
axes[0].tick_params(axis='x', rotation=90)

sns.boxplot(
    data=df,
    x='PURPOSE*',
    y='MINUTES',
    ax=axes[1]
)

axes[1].set_title('Duration by Purpose')
axes[1].tick_params(axis='x', rotation=90)

plt.tight_layout()
plt.show()


# 34. PANDAS DISPLAY OPTIONS

pd.set_option('display.max_rows', 100)

pd.set_option('display.max_columns', 20)

pd.set_option('display.width', 1000)

pd.set_option('display.max_colwidth', 200)

pd.set_option('display.precision', 2)

pd.set_option('display.float_format', '{:.1f}'.format)

pd.set_option('display.expand_frame_repr', False)

pd.set_option('display.large_repr', 'info')

print("\nDATAFRAME DISPLAY")
print(df.head())

# Reset options if required:
# pd.reset_option('all')


# 35. FINAL PROJECT SUMMARY

print("\n")
print("======================================================")
print("          UBER RIDE DATA ANALYSIS SUMMARY")
print("======================================================")

print("\nTOTAL NUMBER OF RIDES:", len(df))

print("\nTOTAL MILES TRAVELLED:", df['MILES*'].sum())

print("\nAVERAGE MILES PER RIDE:", df['MILES*'].mean())

print("\nAVERAGE RIDE DURATION:", df['MINUTES'].mean())

print("\nMOST COMMON STARTING LOCATION:")
print(df['START*'].value_counts().idxmax())

print("\nMOST COMMON DESTINATION:")
print(df['STOP*'].value_counts().idxmax())

print("\nMOST COMMON RIDE PURPOSE:")
print(df['PURPOSE*'].value_counts().idxmax())

print("\nMOST COMMON RIDE CATEGORY:")
print(df['CATEGORY*'].value_counts().idxmax())

print("\nBUSIEST RIDE HOUR:")
print(df['HOUR'].value_counts().idxmax())

print("\nMOST COMMON WEEKDAY:")
print(df['WEEKDAY'].value_counts().idxmax())

print("\nROUND TRIP DISTRIBUTION:")
print(df['ROUND_TRIP'].value_counts())
