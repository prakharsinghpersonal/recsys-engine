"""
Example usage of the Recommendation System Engine
"""
import pandas as pd
from algorithms.collaborative_filtering import UserBasedCF, ItemBasedCF
from algorithms.matrix_factorization import SVDRecommender, NMFRecommender
from algorithms.clustering import UserClustering, HybridRecommender
from evaluation.metrics import RecommendationMetrics
from data.preprocessing import preprocess_data, train_test_split, create_ground_truth
from utils.helpers import generate_sample_data

def main():
    """Main example function"""
    print("=" * 70)
    print("RecSys-Engine: Collaborative Filtering for Recommendations")
    print("=" * 70)
    
    # Generate sample data
    print("\n[1/6] Generating sample user activity data...")
    data = generate_sample_data(n_users=1000, n_items=500, n_interactions=10000)
    print(f"Data shape: {data.shape}")
    print(f"Users: {data['user_id'].nunique()}, Items: {data['item_id'].nunique()}")
    
    # Preprocess data
    print("\n[2/6] Preprocessing data...")
    processed_data = preprocess_data(data, min_user_interactions=3, min_item_interactions=3)
    print(f"Processed data shape: {processed_data.shape}")
    
    # Split data
    print("\n[3/6] Splitting data into train and test sets...")
    train_data, test_data = train_test_split(processed_data, test_size=0.2)
    print(f"Train size: {len(train_data)}, Test size: {len(test_data)}")
    
    # Create ground truth
    ground_truth = create_ground_truth(test_data)
    
    # Test User-Based Collaborative Filtering
    print("\n[4/6] Training User-Based Collaborative Filtering...")
    user_cf = UserBasedCF()
    user_cf.fit(train_data)
    
    # Test Item-Based Collaborative Filtering
    print("Training Item-Based Collaborative Filtering...")
    item_cf = ItemBasedCF()
    item_cf.fit(train_data)
    
    # Test SVD
    print("Training SVD Recommender...")
    svd_rec = SVDRecommender(n_components=50)
    svd_rec.fit(train_data)
    
    # Generate predictions
    print("\n[5/6] Generating recommendations...")
    predictions_user_cf = {}
    predictions_item_cf = {}
    predictions_svd = {}
    
    test_users = list(ground_truth.keys())[:100]  # Evaluate on subset
    
    for user_id in test_users:
        try:
            recs_user = user_cf.recommend(user_id, n=10)
            predictions_user_cf[user_id] = [r['item_id'] for r in recs_user]
            
            recs_item = item_cf.recommend(user_id, n=10)
            predictions_item_cf[user_id] = [r['item_id'] for r in recs_item]
            
            recs_svd = svd_rec.recommend(user_id, n=10)
            predictions_svd[user_id] = [r['item_id'] for r in recs_svd]
        except:
            continue
    
    # Evaluate models
    print("\n[6/6] Evaluating models...")
    
    metrics_user_cf = RecommendationMetrics.evaluate_recommendations(
        predictions_user_cf, ground_truth, k=10
    )
    RecommendationMetrics.print_metrics(metrics_user_cf, "User-Based CF Results")
    
    metrics_item_cf = RecommendationMetrics.evaluate_recommendations(
        predictions_item_cf, ground_truth, k=10
    )
    RecommendationMetrics.print_metrics(metrics_item_cf, "Item-Based CF Results")
    
    metrics_svd = RecommendationMetrics.evaluate_recommendations(
        predictions_svd, ground_truth, k=10
    )
    RecommendationMetrics.print_metrics(metrics_svd, "SVD Results")
    
    # Clustering example
    print("\nClustering Users...")
    clusterer = UserClustering(n_clusters=5, algorithm='kmeans')
    cluster_labels = clusterer.fit_predict(processed_data)
    print(f"Clustered users into {len(set(cluster_labels))} groups")
    
    cluster_stats = clusterer.get_cluster_statistics()
    for cluster_id, stats in cluster_stats.items():
        print(f"  Cluster {cluster_id}: {stats['size']} users")
    
    print("\n" + "=" * 70)
    print("Example completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()

