# capstone-ml-system
Python machine learning capstone that recommends movies using k-nearest neighbors and cosine similarity, compares recommendations with a random baseline, and visualizes MovieLens ratings and genres.

# Movie Recommendations with Python

I built a command-line recommender that uses a MovieLens user's most recently rated movie to suggest 10 similar titles.

- **Features:** I combined genres, common user tags, and average ratings into a feature vector for each movie.
- **Recommendations:** I used scikit-learn's k-nearest neighbors with cosine distance to rank similar movies.
- **Evaluation:** I compared the model with random recommendations by measuring how many of the top 10 movies each user had already rated. The comparison uses the same rating history as the recommender.
- **Visualization:** I plotted rating distributions, genre counts, and average rating versus number of ratings. [View charts](images/)

## Run locally

```bash
python -m pip install -r requirements.txt
python main.py
```

Choose **1** and enter a user ID from **1–610** to see recommendations. Choose **2** to compare models or **3** to export charts.

Data comes from [GroupLens MovieLens Latest Small](data/README.txt), with 100,836 ratings across 9,742 movies.
