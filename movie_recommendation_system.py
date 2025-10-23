# movie_recommendation_system.py
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Flatten, Dense, Concatenate, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

class MovieRecommendationSystem:
    """
    Movie Recommendation System implementing required algorithms only
    """
    
    def __init__(self, data_dir="."):
        self.data_dir = data_dir
        self.movies = None
        self.ratings = None
        self.user_item_matrix = None
        self.sparse_matrix = None
        self.neural_model = None
        
    def load_data(self):
        """Load MovieLens dataset"""
        try:
            self.movies = pd.read_csv('movies.csv')
            self.ratings = pd.read_csv('ratings.csv')
            print(f"✅ Loaded {len(self.ratings)} ratings from {self.ratings['userId'].nunique()} users")
            print(f"✅ Loaded {len(self.movies)} movies")
            return True
        except FileNotFoundError as e:
            print(f"❌ Error loading files: {e}")
            return False
    
    def preprocess_data(self):
        """Preprocess data and create user-item matrix"""
        print("🔄 Preprocessing data...")
        
        # Create user-item matrix
        self.user_item_matrix = self.ratings.pivot(
            index='userId', 
            columns='movieId', 
            values='rating'
        ).fillna(0)
        
        # Convert to sparse matrix for efficiency
        self.sparse_matrix = csr_matrix(self.user_item_matrix.values)
        print(f"✅ Created user-item matrix: {self.sparse_matrix.shape}")
        
    # REQUIRED: Collaborative Filtering (User-Based)
    def user_based_collaborative_filtering(self, user_id, N=10):
        """
        User-Based Collaborative Filtering - REQUIRED ALGORITHM
        """
        try:
            if user_id not in self.user_item_matrix.index:
                return self._get_popular_movies(N)
                
            user_idx = list(self.user_item_matrix.index).index(user_id)
            
            # Calculate user similarity
            user_similarity = cosine_similarity(self.sparse_matrix)
            
            # Get similar users (excluding the user itself)
            similar_users = list(enumerate(user_similarity[user_idx]))
            similar_users = sorted(similar_users, key=lambda x: x[1], reverse=True)[1:11]
            
            # Generate recommendations
            user_ratings = self.sparse_matrix[user_idx].toarray().flatten()
            recommendations = {}
            
            for similar_user_idx, similarity in similar_users:
                similar_user_ratings = self.sparse_matrix[similar_user_idx].toarray().flatten()
                
                for movie_idx, rating in enumerate(similar_user_ratings):
                    if user_ratings[movie_idx] == 0 and rating >= 3.5:
                        movie_id = self.user_item_matrix.columns[movie_idx]
                        if movie_id not in recommendations:
                            recommendations[movie_id] = 0
                        recommendations[movie_id] += similarity * rating
            
            # Get top N recommendations
            if recommendations:
                top_recommendations = sorted(recommendations.items(), 
                                           key=lambda x: x[1], reverse=True)[:N]
                return [movie_id for movie_id, _ in top_recommendations]
            else:
                return self._get_popular_movies(N)
                
        except Exception as e:
            print(f"❌ User-based CF error: {e}")
            return self._get_popular_movies(N)
    
    # REQUIRED: Matrix Factorization (SVD)
    def matrix_factorization_svd(self, user_id, N=10, n_components=50):
        """
        Matrix Factorization using SVD 
        """
        try:
            if user_id not in self.user_item_matrix.index:
                return self._get_popular_movies(N)
                
            user_idx = list(self.user_item_matrix.index).index(user_id)
            
            # Perform Truncated SVD
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            reduced_matrix = svd.fit_transform(self.sparse_matrix)
            
            # Reconstruct the matrix
            reconstructed_matrix = reduced_matrix @ svd.components_
            
            user_predicted_ratings = reconstructed_matrix[user_idx]
            user_actual_ratings = self.sparse_matrix[user_idx].toarray().flatten()
            
            # Find movies not rated by user
            unrated_movies = np.where(user_actual_ratings == 0)[0]
            
            # Get predictions for unrated movies
            movie_predictions = []
            for movie_idx in unrated_movies:
                movie_id = self.user_item_matrix.columns[movie_idx]
                prediction = user_predicted_ratings[movie_idx]
                movie_predictions.append((movie_id, prediction))
            
            # Get top N recommendations
            if movie_predictions:
                top_recommendations = sorted(movie_predictions, 
                                           key=lambda x: x[1], reverse=True)[:N]
                return [movie_id for movie_id, _ in top_recommendations]
            else:
                return self._get_popular_movies(N)
                
        except Exception as e:
            print(f"❌ SVD error: {e}")
            return self._get_popular_movies(N)
    
    #  Neural Collaborative Filtering
    def build_neural_collaborative_filtering(self, num_users, num_movies, embedding_size=50):
        """
        Build neural collaborative filtering model - OPTIONAL ENHANCEMENT
        """
        # User pathway
        user_input = Input(shape=(1,), name='user_input')
        user_embedding = Embedding(num_users, embedding_size, name='user_embedding')(user_input)
        user_vec = Flatten()(user_embedding)
        
        # Movie pathway  
        movie_input = Input(shape=(1,), name='movie_input')
        movie_embedding = Embedding(num_movies, embedding_size, name='movie_embedding')(movie_input)
        movie_vec = Flatten()(movie_embedding)
        
        # Concatenate features
        concat = Concatenate()([user_vec, movie_vec])
        
        # Deep layers
        dense1 = Dense(64, activation='relu')(concat)
        dense2 = Dense(32, activation='relu')(dense1)
        
        # Output layer
        output = Dense(1, activation='linear')(dense2)
        
        # Create model
        model = Model([user_input, movie_input], output)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        return model
    
    def neural_collaborative_filtering(self, user_id, N=10):
        """
        Neural collaborative filtering - OPTIONAL ENHANCEMENT
        """
        try:
            if not hasattr(self, 'neural_model') or self.neural_model is None:
                self._train_neural_model()
            
            if user_id not in self.ratings['userId'].values:
                return self._get_popular_movies(N)
            
            # Get all movies
            all_movies = self.movies['movieId'].values
            
            # Create user-movie pairs for prediction
            user_array = np.array([user_id] * len(all_movies))
            movie_array = all_movies
            
            # Predict ratings
            predictions = self.neural_model.predict(
                [user_array, movie_array], 
                batch_size=1024, 
                verbose=0
            )
            
            # Get user's rated movies to exclude them
            user_rated_movies = self.ratings[
                self.ratings['userId'] == user_id
            ]['movieId'].values
            
            # Create movie-prediction pairs and filter out already rated
            movie_predictions = []
            for movie_id, prediction in zip(all_movies, predictions.flatten()):
                if movie_id not in user_rated_movies:
                    movie_predictions.append((movie_id, prediction))
            
            # Sort by predicted rating and get top N
            movie_predictions.sort(key=lambda x: x[1], reverse=True)
            top_recommendations = movie_predictions[:N]
            
            return [movie_id for movie_id, _ in top_recommendations]
            
        except Exception as e:
            print(f"❌ Neural CF error: {e}")
            return self._get_popular_movies(N)
    
    def _train_neural_model(self, epochs=5):
        """Train neural collaborative filtering model"""
        print("🔄 Training neural model...")
        
        # Prepare data
        user_ids = self.ratings['userId'].values
        movie_ids = self.ratings['movieId'].values
        ratings = self.ratings['rating'].values
        
        # Build model
        num_users = max(user_ids) + 1
        num_movies = max(movie_ids) + 1
        
        self.neural_model = self.build_neural_collaborative_filtering(num_users, num_movies)
        
        # Train model
        self.neural_model.fit(
            [user_ids, movie_ids], 
            ratings,
            batch_size=64,
            epochs=epochs,
            verbose=0
        )
        
        print("✅ Neural model trained")
    
    def _get_popular_movies(self, N=10):
        """Get popular movies as fallback"""
        movie_stats = self.ratings.groupby('movieId').agg({
            'rating': ['count', 'mean']
        }).round(2)
        movie_stats.columns = ['rating_count', 'rating_mean']
        movie_stats = movie_stats.reset_index()
        
        # Filter movies with minimum number of ratings
        min_ratings = 5
        popular_movies = movie_stats[movie_stats['rating_count'] >= min_ratings]
        
        # Score = (number of ratings) * (average rating)
        popular_movies['score'] = popular_movies['rating_count'] * popular_movies['rating_mean']
        popular_movies = popular_movies.sort_values('score', ascending=False)
        
        return popular_movies['movieId'].head(N).tolist()
    
    def get_movie_details(self, movie_ids):
        """Get movie titles and genres for given movie IDs"""
        movies_info = []
        for movie_id in movie_ids:
            movie_info = self.movies[self.movies['movieId'] == movie_id]
            if not movie_info.empty:
                movies_info.append({
                    'movieId': movie_id,
                    'title': movie_info['title'].iloc[0],
                    'genres': movie_info['genres'].iloc[0]
                })
            else:
                movies_info.append({
                    'movieId': movie_id,
                    'title': f"Movie {movie_id}",
                    'genres': 'Unknown'
                })
        return movies_info

# REQUIRED: Evaluation Metrics
def evaluate_model(recommender, method='svd', K=10, test_ratio=0.2):
    """
    Evaluate model using Precision@K, Recall@K, and NDCG - 
    """
    # Split data into train and test
    ratings = recommender.ratings.copy()
    
    # Create train-test split
    train_ratings, test_ratings = train_test_split(ratings, test_size=test_ratio, random_state=42)
    
    # Reinitialize with training data
    train_recommender = MovieRecommendationSystem()
    train_recommender.movies = recommender.movies
    train_recommender.ratings = train_ratings
    train_recommender.preprocess_data()
    
    # Initialize metrics
    precision_sum = 0
    recall_sum = 0
    ndcg_sum = 0
    user_count = 0
    
    # Test users (sample for efficiency)
    test_users = test_ratings['userId'].unique()[:30]
    
    for user_id in test_users:
        try:
            # Get user's actual ratings from test set
            user_test_ratings = test_ratings[test_ratings['userId'] == user_id]
            actual_positives = set(user_test_ratings[user_test_ratings['rating'] >= 3.5]['movieId'].values)
            
            if len(actual_positives) == 0:
                continue
                
            # Get recommendations using the specified method
            if method == 'user_cf':
                recommendations = train_recommender.user_based_collaborative_filtering(user_id, N=K)
            elif method == 'svd':
                recommendations = train_recommender.matrix_factorization_svd(user_id, N=K)
            elif method == 'neural':
                recommendations = train_recommender.neural_collaborative_filtering(user_id, N=K)
            
            # Calculate metrics
            hits = len(set(recommendations) & actual_positives)
            
            precision = hits / K
            recall = hits / len(actual_positives) if len(actual_positives) > 0 else 0
            
            # NDCG calculation
            relevance_scores = [1 if movie in actual_positives else 0 for movie in recommendations]
            ideal_scores = sorted([1] * min(len(actual_positives), K) + [0] * max(0, K - len(actual_positives)), reverse=True)
            
            # Calculate DCG
            dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevance_scores))
            idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_scores))
            
            ndcg = dcg / idcg if idcg > 0 else 0
            
            precision_sum += precision
            recall_sum += recall
            ndcg_sum += ndcg
            user_count += 1
            
        except Exception as e:
            continue
    
    if user_count == 0:
        return 0, 0, 0
    
    return precision_sum/user_count, recall_sum/user_count, ndcg_sum/user_count

#  Recommendation Function
def recommend_movies(user_id, N=10, method='svd'):
    """
    Main recommendation function -
    Parameters:
    user_id (int): ID of the user to recommend movies for
    N (int): Number of recommendations to return
    method (str): Method to use ('user_cf', 'svd', 'neural')
    
    Returns:
    list: List of recommended movie IDs
    """
    
    # Initialize and load data
    recommender = MovieRecommendationSystem()
    
    if not recommender.load_data():
        raise Exception("Failed to load MovieLens data")
        
    recommender.preprocess_data()
    
    if method == 'user_cf':
        return recommender.user_based_collaborative_filtering(user_id, N)
    elif method == 'svd':
        return recommender.matrix_factorization_svd(user_id, N)
    elif method == 'neural':
        return recommender.neural_collaborative_filtering(user_id, N)
    else:
        raise ValueError("Invalid method. Choose from 'user_cf', 'svd', 'neural'")

# Test the system
if __name__ == "__main__":
    print("🎬 Movie Recommendation System - Required Algorithms Only")
    print("=" * 60)
    
    # Initialize
    recommender = MovieRecommendationSystem()
    
    if recommender.load_data():
        recommender.preprocess_data()
        
        print(f"\n📊 Dataset Overview:")
        print(f"   Users: {recommender.ratings['userId'].nunique()}")
        print(f"   Movies: {len(recommender.movies)}")
        print(f"   Ratings: {len(recommender.ratings)}")
        
        # Test recommendations for user 1
        test_user_id = 1
        print(f"\n🎯 Testing recommendations for user {test_user_id}:")
        
        methods = [
            ('User-Based CF', 'user_cf'),
            ('SVD Matrix Factorization', 'svd'),
            ('Neural CF (Optional)', 'neural')
        ]
        
        for method_name, method_code in methods:
            try:
                recommendations = recommend_movies(test_user_id, 3, method_code)
                movie_details = recommender.get_movie_details(recommendations)
                
                print(f"\n   {method_name}:")
                for i, movie in enumerate(movie_details, 1):
                    print(f"     {i}. {movie['title']}")
                    
            except Exception as e:
                print(f"   {method_name}: Error - {e}")
        
        print(f"\n✅ System implemented with required algorithms only!")
        
    else:
        print("❌ Failed to load data")