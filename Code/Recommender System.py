
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

# First import the data sets and list the all columns in an array 

#First data set and columns
ratings = pd.read_csv('ratings_movies.csv')
columns = ['userId', 'movieId', 'rating']

#Second dataset and columns
movies = pd.read_csv('movies.csv')
columns = ['movieId','title','genres']

# Merge the two datasets on one of the column names that are present in both datasets 

combined_movies_data = pd.merge(ratings,movies, on = 'movieId')
combined_movies_data.head()

# Make a utility matrix of the ratings

#Values are values that going in the utilities matrix
#The index is vertical with each index being in a row
#The titles are places horizontally into columns
#Fill value is when there is no data present and fills the column with 0
rating_utility_matrix = combined_movies_data.pivot_table(values = 'rating', index = "userId", columns = 'title',fill_value = 0)
rating_utility_matrix.head()


#Shows the amount of rows and columns in a data set
rating_utility_matrix.shape
# 1) Need to transpose/make the columns into rows and rows into columns meaning the moviess become rows and users become columns

#.T command is for transposing
X = rating_utility_matrix.T
#This creates an algorithm to shrink the number of users in 30 components
SVD = TruncatedSVD(n_components=30)
#Then it is applied to the transposed matrix of X, causing it to be transformed
transpose_matrix = SVD.fit_transform(X)
#The output of the shape is (812, 30) meaning there 30 users as columns and 812 moviess as rows
transpose_matrix.shape
# Now need to find the correlation between a movie and other given moviess based on reader preferences using correlation coefficients

#A correlation matrix shows the pearson correlation(linear correlation) between a pair of variables
    #Pearson correlation shows correlation through numbers between -1(negative correlation),0(no correlation) and 1(positive correlation)
    #Need to look for correlations close to 1
corr_matrix = np.corrcoef(transpose_matrix)
movies = rating_utility_matrix.columns
movies_list = list(movies)
print(movies_list)
#Hunger Games is an example of a movie someone may like and that is inputed into the system
movie_selected = movies_list.index("The Hunger Games: Mockingjay - Part 1 (2014)")
#This gives all correlation values for 1984
corr_1984 = corr_matrix[movie_selected]

# Recommended items can only be close to 1 meaning 0.8 to 1

#This uses a boolean mask meaning it looks through each movie until the correlation matrix is true and then outputs that Movie
list(movies[(corr_1984 > 0.8) & (corr_1984 < 1.0)])


