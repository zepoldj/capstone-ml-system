import pandas as pd
from models import KNN_Recommender, Random_Recommender
from tests import test_topN
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

RATINGS_PATH = "data/ratings.csv"
MOVIES_PATH = "data/movies.csv"
TAGS_PATH = "data/tags.csv"

def load_and_preprocess_data():
    ratings = pd.read_csv(RATINGS_PATH)
    ratings = ratings.sort_values(by='timestamp', ascending=False)
    
    movies = pd.read_csv(MOVIES_PATH)
    genres_expanded = movies['genres'].str.get_dummies(sep='|')
    movies_with_genres = pd.concat([movies[['movieId']], genres_expanded], axis=1)
    
    title_to_id = dict(zip(movies['title'], movies['movieId']))
    id_to_title = dict(zip(movies['movieId'], movies['title']))

    tags = pd.read_csv(TAGS_PATH)
    tags['tag'] = tags['tag'].str.lower().str.strip()
    tag_counts = tags['tag'].value_counts()
    common_tags = tag_counts[tag_counts >= 10].index

    tags_filtered = tags[tags['tag'].isin(common_tags)]
    tags_filtered = tags_filtered.drop_duplicates(subset=['movieId', 'tag'])
    tags_one_hot = tags_filtered.assign(value=1).pivot_table(index='movieId', columns='tag', values='value', fill_value=0).reset_index()

    avg_ratings = ratings.groupby('movieId')['rating'].mean().reset_index()
    avg_ratings.columns = ['movieId', 'avg_rating']

    features = movies_with_genres.merge(avg_ratings, on='movieId', how='left')
    features = features.merge(tags_one_hot, on='movieId', how='left')
    features = features.fillna(0)
    
    feature_matrix = features.set_index('movieId')

    return {
        'movies': movies,
        'ratings': ratings,
        'tags': tags_filtered,
        'title_id': title_to_id,
        'id_title': id_to_title,
        'feature': feature_matrix,
        'users': ratings['userId'].unique()
    }

def print_menu():
    print("Menu Options")
    print("1. Get Movie Recommendations.")
    print("2. Compare KNN Model vs Random Model.")
    print("3. Export visualizations.")
    print("q. Quit.")

def load_or_create_model(debug=False):
    if os.path.exists('models/knn_model.pkl'):
        model = joblib.load('models/knn_model.pkl')
        if debug: print("Model already exists. Loading it now...")
    else:
        model = KNN_Recommender(dataset)
    return model

dataset = load_and_preprocess_data()
print("**** ML Recommendation System ****\n")
print_menu()
user_in = input("What would you like to do? (Enter 1, 2, 3, or q) ")

while user_in != 'q':
    if user_in == '1':
        user_id = int(input("Enter a User ID between 1 and 610: "))
        if user_id < 1 or user_id > 610:
            print("\nUser ID was not between 1 and 610.")
        else:
            model = load_or_create_model(True)
            os.makedirs("models", exist_ok=True)
            joblib.dump(model, 'models/knn_model.pkl')

            print("\nKNN MODEL RECOMMENDS\n")
            results = model.recommend_for_user(user_id=user_id, n=10, printInfo=True)
            print("\nWe recommend you watch:")
            for title, similarity in results:
                similarity_str = f"{similarity:.2f}" if similarity is not None else "N/A"
                print(f"{title} (Similarity: {similarity_str})")


    if user_in == '2':
        tester = test_topN(dataset['users'], dataset)
        print("Getting the tester ready...")

        print("***** Baseline Test - Random Recommendations *****")
        model = Random_Recommender(dataset)
        tester.test_model(model=model)

        print()
        print("***** Model Test - KNN Recommendations *****")
        model = load_or_create_model()
        tester.test_model(model=model)



    if user_in == '3':
        print("\nGenerating visualizations...")
        os.makedirs("images", exist_ok=True)

        plt.figure(figsize=(8, 5))
        sns.histplot(dataset['ratings']['rating'], bins=10, kde=False)
        plt.title('User Rating Distribution')
        plt.xlabel('Rating')
        plt.ylabel('Count')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('images/user_rating_distribution.png')
        plt.close()


        all_genres = dataset['movies']['genres'].str.split('|').explode()
        genre_counts = all_genres.value_counts().sort_values(ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(x=genre_counts.index, y=genre_counts.values)
        plt.title('Most Common Movie Genres')
        plt.xlabel('Genre')
        plt.ylabel('Number of Movies')
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('images/most_common_genres.png')
        plt.close()


        rating_stats = dataset['ratings'].groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=rating_stats, x='count', y='mean', alpha=0.6)
        plt.title('Average Rating vs. Number of Ratings')
        plt.xlabel('Number of Ratings')
        plt.ylabel('Average Rating')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('images/avg_rating_vs_num_ratings.png')
        plt.close()

        print("Done! Visualizations exported to the images folder.")




    print()
    print_menu()
    user_in = input("What would you like to do? (Enter 1, 2, 3, or q) ")