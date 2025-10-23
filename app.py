# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from movie_recommendation_system import MovieRecommendationSystem, recommend_movies, evaluate_model

# Set page configuration
st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #1F51FF;
        margin: 1rem 0 0.5rem 0;
        border-bottom: 2px solid #1F51FF;
        padding-bottom: 0.5rem;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.8rem 0;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_recommendation_system():
    """Load and cache the recommendation system"""
    recommender = MovieRecommendationSystem()
    if recommender.load_data():
        recommender.preprocess_data()
        return recommender
    return None

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">Movie Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; margin-bottom: 2rem;'>
        <h3 style='color: #666;'>MovieLens 100K Dataset</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Load recommendation system
    with st.spinner("Loading recommendation engine..."):
        recommender = load_recommendation_system()
    
    if recommender is None:
        st.error("❌ Could not load the recommendation system. Please check your data files.")
        return
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # User selection
    user_ids = sorted(recommender.ratings['userId'].unique())
    selected_user = st.sidebar.selectbox("👤 Select User ID:", user_ids)
    
    # Number of recommendations
    num_recommendations = st.sidebar.slider("🔢 Number of Recommendations:", min_value=5, max_value=20, value=10)
    
    # Recommendation method (Only required methods)
    method = st.sidebar.selectbox(
        "🤖 Recommendation Method:",
        ['svd', 'user_cf', 'neural'],
        format_func=lambda x: {
            'user_cf': '👥 User-Based Collaborative Filtering',
            'svd': '📊 Matrix Factorization (SVD)',
            'neural': '🧠 Neural Collaborative Filtering '
        }[x]
    )
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<div class="sub-header">🎯 Movie Recommendations</div>', unsafe_allow_html=True)
        
        if st.button("Generate Recommendations", type="primary"):
            with st.spinner("Analyzing user preferences..."):
                try:
                    recommendations = recommend_movies(selected_user, num_recommendations, method)
                    movie_details = recommender.get_movie_details(recommendations)
                    
                    st.success(f"✅ Generated {len(recommendations)} recommendations!")
                    
                    # Display recommendations
                    for i, movie in enumerate(movie_details, 1):
                        movie_ratings = recommender.ratings[recommender.ratings['movieId'] == movie['movieId']]
                        avg_rating = movie_ratings['rating'].mean()
                        num_ratings = len(movie_ratings)
                        
                        st.markdown(f"""
                        <div class="recommendation-card">
                            <h3>#{i} {movie['title']}</h3>
                            <p><strong>Genres:</strong> {movie['genres']}</p>
                            <p><strong>Average Rating:</strong> {avg_rating:.2f}/5.0 ({num_ratings} ratings)</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                except Exception as e:
                    st.error(f"❌ Error generating recommendations: {e}")
        
        # Model Evaluation Section
        st.markdown('<div class="sub-header">📈 Model Evaluation</div>', unsafe_allow_html=True)
        
        if st.button("Run Evaluation"):
            with st.spinner("Evaluating models..."):
                try:
                    # Evaluate all required methods
                    methods_to_evaluate = ['user_cf', 'svd', 'neural']
                    results = {}
                    
                    for method_name in methods_to_evaluate:
                        precision, recall, ndcg = evaluate_model(recommender, method=method_name, K=10)
                        results[method_name] = {
                            'Precision@10': precision,
                            'Recall@10': recall,
                            'NDCG@10': ndcg
                        }
                    
                    # Display results
                    eval_data = []
                    for method_name, metrics in results.items():
                        method_display = {
                            'user_cf': 'User-Based CF',
                            'svd': 'SVD Matrix Factorization', 
                            'neural': 'Neural CF'
                        }[method_name]
                        
                        eval_data.append({
                            'Algorithm': method_display,
                            'Precision@10': f"{metrics['Precision@10']:.4f}",
                            'Recall@10': f"{metrics['Recall@10']:.4f}",
                            'NDCG@10': f"{metrics['NDCG@10']:.4f}"
                        })
                    
                    eval_df = pd.DataFrame(eval_data)
                    st.dataframe(eval_df.set_index('Algorithm'), use_container_width=True)
                    
                    # Show best method
                    best_method = max(results.items(), key=lambda x: x[1]['Precision@10'])
                    best_method_display = {
                        'user_cf': 'User-Based Collaborative Filtering',
                        'svd': 'SVD Matrix Factorization',
                        'neural': 'Neural Collaborative Filtering'
                    }[best_method[0]]
                    
                    st.success(f"🏆 Best Algorithm: **{best_method_display}**")
                    
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
    
    with col2:
        st.markdown('<div class="sub-header">📊 System Info</div>', unsafe_allow_html=True)
        
        # Metrics
        st.metric("👥 Users", recommender.ratings['userId'].nunique())
        st.metric("🎬 Movies", len(recommender.movies))
        st.metric("⭐ Ratings", f"{len(recommender.ratings):,}")
        st.metric("📊 Avg Rating", f"{recommender.ratings['rating'].mean():.2f}")
        
        # User profile
        st.markdown('<div class="sub-header">👤 User Profile</div>', unsafe_allow_html=True)
        user_ratings = recommender.ratings[recommender.ratings['userId'] == selected_user]
        
        if not user_ratings.empty:
            avg_rating = user_ratings['rating'].mean()
            num_rated = len(user_ratings)
            st.write(f"**Rated Movies:** {num_rated}")
            st.write(f"**Average Rating:** {avg_rating:.2f} ⭐")
        else:
            st.info("New user - recommending popular movies")

if __name__ == "__main__":
    main()