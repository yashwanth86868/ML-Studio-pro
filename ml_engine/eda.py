import matplotlib.pyplot as plt
import seaborn as sns

def generate_histogram(df, column):
    fig, ax = plt.subplots()
    sns.histplot(df[column].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribution of {column}")
    return fig

def generate_boxplot(df, column):
    fig, ax = plt.subplots()
    sns.boxplot(x=df[column], ax=ax)
    ax.set_title(f"Boxplot of {column}")
    return fig

def generate_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(9, 6))
    corr = df.select_dtypes(include="number").corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig

def generate_scatterplot(df, x_column, y_column):
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x=x_column, y=y_column, ax=ax)
    ax.set_title(f"{x_column} vs {y_column}")
    return fig
