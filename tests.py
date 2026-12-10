import random
import numpy as np

class test_topN():
    def __init__(self, unique_users, dataset):
        self.unique_users = unique_users
        self.dataset = dataset

    def test_model(self, model, tests=5, n=10):
        self.model = model
        final_accuracies = []
        for i in range(tests):
            sample_users = random.sample(list(self.unique_users), min(100, len(self.unique_users)))

            accuracies = []
            for user in sample_users:
                result = self.evaluate_recommendation_accuracy(model, user, n=n)
                if isinstance(result, dict):
                    accuracies.append(result['accuracy'])

            average_accuracy = np.mean(accuracies) if accuracies else 0
            final_accuracies.append(average_accuracy)
            print(f"Average accuracy for round {i + 1}: {average_accuracy:.2f}")
        print(f"Final average accuracy {np.mean(final_accuracies):.2f}")


    def evaluate_recommendation_accuracy(self, model, user_id, n=10):
        recommendations = model.recommend_for_user(user_id, n=n)
        if isinstance(recommendations, str):
            return recommendations

        rated_movies = set(self.dataset['ratings'][self.dataset['ratings']['userId'] == user_id]['movieId'])


        recommended_titles = [title for title, _ in recommendations]
        title_to_id_rev = {v: k for k, v in self.dataset['id_title'].items()}
        recommended_ids = [title_to_id_rev.get(title) for title in recommended_titles]

        already_rated = [mid for mid in recommended_ids if mid in rated_movies]
        accuracy = len(already_rated) / len(recommended_ids)

        return {
            'user_id': user_id,
            'recommendations_rated': len(already_rated),
            'total_recommendations': len(recommended_ids),
            'accuracy': round(accuracy, 2)
        }