import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import random
import numpy as np


class Random_Recommender():
    def __init__(self, dataset):
        self.dataset = dataset

    def recommend_for_user(self, user_id=-1, n=10, printInfo=False):
        all_movies = list(self.dataset['id_title'].keys())
        random_ids = random.sample(all_movies, n)
        return [(self.dataset['id_title'][mid], None) for mid in random_ids]


class KNN_Recommender():
    def __init__(self, dataset):
        self.dataset = dataset
        self.model_knn = NearestNeighbors(metric='cosine', algorithm='brute')

        self.scaler = StandardScaler()
        self.normalized_features = self.scaler.fit_transform(self.dataset['feature'])

        self.model_knn.fit(self.normalized_features)


    def recommend_for_user(self, user_id, n=10, printInfo=False):
        # Get user's most recently rated movie
        recent = self.dataset['ratings'][self.dataset['ratings']['userId'] == user_id]
        if recent.empty:
            return f"No ratings found for user ID {user_id}."

        last_movie_id = recent.iloc[0]['movieId']

        if last_movie_id not in self.dataset['feature'].index:
            return f"Movie ID {last_movie_id} (last watched by user) not found in feature matrix."

        movie_title = self.dataset['id_title'].get(last_movie_id, "Unknown Title")

        if printInfo: print(f"User {user_id}'s most recently rated movie: '{movie_title}' (ID: {last_movie_id})")

        movie_idx = self.dataset['feature'].index.get_loc(last_movie_id)
        distances, indices = self.model_knn.kneighbors(
            [self.normalized_features[movie_idx]], n_neighbors=n+1
        )

        recommended_ids = self.dataset['feature'].index[indices.flatten()[1:]]
        recommended_distances = distances.flatten()[1:]

        recommendations = [
            (self.dataset['id_title'].get(movie_id, "Unknown"), 1 - dist)
            for movie_id, dist in zip(recommended_ids, recommended_distances)
        ]

        return recommendations