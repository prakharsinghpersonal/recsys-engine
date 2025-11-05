"""
Clustering Algorithms for User Segmentation
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from typing import List, Dict, Optional

class UserClustering:
    """User Clustering for Recommendation Segmentation"""
    
    def __init__(self, n_clusters: int = 5, algorithm: str = 'kmeans'):
        """
        Initialize User Clustering
        
        Args:
            n_clusters: Number of clusters
            algorithm: Clustering algorithm ('kmeans' or 'hierarchical')
        """
        self.n_clusters = n_clusters
        self.algorithm = algorithm
        self.model = None
        self.user_features = None
        self.user_ids = None
        self.cluster_labels = None
        
    def fit_predict(self, data: pd.DataFrame, 
                   feature_cols: Optional[List[str]] = None) -> np.ndarray:
        """
        Fit clustering model and predict cluster labels
        
        Args:
            data: User activity data
            feature_cols: Columns to use as features (if None, aggregates all)
            
        Returns:
            Cluster labels for each user
        """
        # Aggregate user features
        if feature_cols is None:
            # Create user features from activity data
            user_features = self._extract_user_features(data)
        else:
            user_features = data[feature_cols].values
        
        self.user_features = user_features
        self.user_ids = data['user_id'].unique() if 'user_id' in data.columns else None
        
        # Initialize and fit clustering model
        if self.algorithm == 'kmeans':
            self.model = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        elif self.algorithm == 'hierarchical':
            self.model = AgglomerativeClustering(n_clusters=self.n_clusters)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        self.cluster_labels = self.model.fit_predict(user_features)
        
        return self.cluster_labels
    
    def _extract_user_features(self, data: pd.DataFrame) -> np.ndarray:
        """
        Extract user features from activity data
        
        Args:
            data: User activity data
            
        Returns:
            Feature matrix
        """
        # Aggregate user statistics
        user_stats = data.groupby('user_id').agg({
            'item_id': 'count',  # Number of interactions
            'rating': ['mean', 'std', 'min', 'max']  # Rating statistics
        }).fillna(0)
        
        # Flatten column names
        user_stats.columns = ['_'.join(col).strip() for col in user_stats.columns.values]
        
        return user_stats.values
    
    def get_cluster_users(self, cluster_id: int) -> List[str]:
        """
        Get users in a specific cluster
        
        Args:
            cluster_id: Cluster ID
            
        Returns:
            List of user IDs in the cluster
        """
        if self.cluster_labels is None or self.user_ids is None:
            raise ValueError("Model not fitted. Call fit_predict() first.")
        
        mask = self.cluster_labels == cluster_id
        return self.user_ids[mask].tolist()
    
    def get_user_cluster(self, user_id: str) -> int:
        """
        Get cluster assignment for a user
        
        Args:
            user_id: User ID
            
        Returns:
            Cluster ID
        """
        if self.cluster_labels is None or self.user_ids is None:
            raise ValueError("Model not fitted. Call fit_predict() first.")
        
        if user_id not in self.user_ids:
            raise ValueError(f"User {user_id} not found in data")
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        return int(self.cluster_labels[user_idx])
    
    def get_cluster_statistics(self) -> Dict:
        """
        Get statistics for each cluster
        
        Returns:
            Dictionary with cluster statistics
        """
        if self.cluster_labels is None:
            raise ValueError("Model not fitted. Call fit_predict() first.")
        
        stats = {}
        for cluster_id in range(self.n_clusters):
            mask = self.cluster_labels == cluster_id
            cluster_features = self.user_features[mask]
            
            stats[cluster_id] = {
                'size': int(np.sum(mask)),
                'mean_features': cluster_features.mean(axis=0).tolist(),
                'std_features': cluster_features.std(axis=0).tolist()
            }
        
        return stats


class HybridRecommender:
    """Hybrid Recommender combining clustering and collaborative filtering"""
    
    def __init__(self, n_clusters: int = 5):
        """
        Initialize Hybrid Recommender
        
        Args:
            n_clusters: Number of user clusters
        """
        self.n_clusters = n_clusters
        self.clusterer = UserClustering(n_clusters=n_clusters)
        self.cluster_recommenders = {}
        self.user_clusters = None
        
    def fit(self, data: pd.DataFrame):
        """
        Fit the hybrid recommender
        
        Args:
            data: User activity data
        """
        # Cluster users
        self.user_clusters = self.clusterer.fit_predict(data)
        
        # Train separate recommenders for each cluster
        from algorithms.collaborative_filtering import UserBasedCF
        
        unique_clusters = np.unique(self.user_clusters)
        user_ids = data['user_id'].unique()
        
        for cluster_id in unique_clusters:
            cluster_users = user_ids[self.user_clusters == cluster_id]
            cluster_data = data[data['user_id'].isin(cluster_users)]
            
            if len(cluster_data) > 0:
                recommender = UserBasedCF()
                recommender.fit(cluster_data)
                self.cluster_recommenders[cluster_id] = recommender
    
    def recommend(self, user_id: str, n: int = 10) -> List[Dict]:
        """
        Get recommendations using cluster-specific model
        
        Args:
            user_id: User ID
            n: Number of recommendations
            
        Returns:
            List of recommended items
        """
        if self.user_clusters is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get user's cluster
        user_ids = self.clusterer.user_ids
        if user_id not in user_ids:
            # Fallback to popularity
            return []
        
        user_idx = np.where(user_ids == user_id)[0][0]
        cluster_id = int(self.clusterer.cluster_labels[user_idx])
        
        # Get recommendations from cluster-specific model
        if cluster_id in self.cluster_recommenders:
            return self.cluster_recommenders[cluster_id].recommend(user_id, n)
        else:
            return []

