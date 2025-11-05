"""
Collaborative Filtering Algorithms for Recommendations
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Optional
from scipy.sparse import csr_matrix

class UserBasedCF:
    """User-Based Collaborative Filtering"""
    
    def __init__(self, similarity_metric='cosine', min_common_items=5):
        """
        Initialize User-Based Collaborative Filtering
        
        Args:
            similarity_metric: Similarity metric ('cosine', 'pearson', 'euclidean')
            min_common_items: Minimum common items for similarity computation
        """
        self.similarity_metric = similarity_metric
        self.min_common_items = min_common_items
        self.user_item_matrix = None
        self.user_similarity = None
        self.user_ids = None
        self.item_ids = None
        
    def fit(self, data: pd.DataFrame):
        """
        Train the user-based collaborative filtering model
        
        Args:
            data: DataFrame with columns ['user_id', 'item_id', 'rating']
        """
        # Create user-item matrix
        self.user_item_matrix = data.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating',
            fill_value=0
        )
        
        self.user_ids = self.user_item_matrix.index.values
        self.item_ids = self.user_item_matrix.columns.values
        
        # Compute user similarity
        if self.similarity_metric == 'cosine':
            self.user_similarity = cosine_similarity(self.user_item_matrix.values)
        else:
            # For other metrics, use correlation
            self.user_similarity = np.corrcoef(self.user_item_matrix.values)
            
        # Handle NaN values
        self.user_similarity = np.nan_to_num(self.user_similarity, nan=0.0)
        
        # Set diagonal to 0 (self-similarity)
        np.fill_diagonal(self.user_similarity, 0)
    
    def recommend(self, user_id: str, n_recommendations: int = 10) -> List[Dict]:
        """
        Get recommendations for a user
        
        Args:
            user_id: User ID
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of recommended items with scores
        """
        if self.user_item_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if user_id not in self.user_ids:
            # Cold start: return popular items
            return self._get_popular_items(n_recommendations)
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Get similar users
        similar_users = self.user_similarity[user_idx]
        
        # Weighted sum of ratings from similar users
        recommendations = np.dot(similar_users, self.user_item_matrix.values)
        
        # Remove items already rated by user
        recommendations[user_ratings > 0] = -1
        
        # Get top recommendations
        top_indices = np.argsort(recommendations)[::-1][:n_recommendations]
        
        results = []
        for idx in top_indices:
            if recommendations[idx] > 0:
                results.append({
                    'item_id': self.item_ids[idx],
                    'score': float(recommendations[idx]),
                    'method': 'user_based_cf'
                })
        
        return results[:n_recommendations]
    
    def _get_popular_items(self, n: int) -> List[Dict]:
        """Get popular items for cold start"""
        item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)
        return [
            {'item_id': item_id, 'score': float(score), 'method': 'popularity'}
            for item_id, score in item_popularity.head(n).items()
        ]


class ItemBasedCF:
    """Item-Based Collaborative Filtering"""
    
    def __init__(self, similarity_metric='cosine', min_common_users=5):
        """
        Initialize Item-Based Collaborative Filtering
        
        Args:
            similarity_metric: Similarity metric ('cosine', 'pearson')
            min_common_users: Minimum common users for similarity computation
        """
        self.similarity_metric = similarity_metric
        self.min_common_users = min_common_users
        self.user_item_matrix = None
        self.item_similarity = None
        self.user_ids = None
        self.item_ids = None
        
    def fit(self, data: pd.DataFrame):
        """
        Train the item-based collaborative filtering model
        
        Args:
            data: DataFrame with columns ['user_id', 'item_id', 'rating']
        """
        # Create user-item matrix
        self.user_item_matrix = data.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating',
            fill_value=0
        )
        
        self.user_ids = self.user_item_matrix.index.values
        self.item_ids = self.user_item_matrix.columns.values
        
        # Compute item similarity
        if self.similarity_metric == 'cosine':
            self.item_similarity = cosine_similarity(self.user_item_matrix.values.T)
        else:
            # For correlation-based similarity
            item_matrix = self.user_item_matrix.values.T
            self.item_similarity = np.corrcoef(item_matrix)
            
        # Handle NaN values
        self.item_similarity = np.nan_to_num(self.item_similarity, nan=0.0)
        
        # Set diagonal to 0 (self-similarity)
        np.fill_diagonal(self.item_similarity, 0)
    
    def recommend(self, user_id: str, n: int = 10) -> List[Dict]:
        """
        Get recommendations for a user
        
        Args:
            user_id: User ID
            n: Number of recommendations to return
            
        Returns:
            List of recommended items with scores
        """
        if self.user_item_matrix is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if user_id not in self.user_ids:
            # Cold start
            item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)
            return [
                {'item_id': item_id, 'score': float(score), 'method': 'popularity'}
                for item_id, score in item_popularity.head(n).items()
            ]
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Weighted sum based on item similarities
        recommendations = np.dot(user_ratings, self.item_similarity)
        
        # Remove items already rated
        recommendations[user_ratings > 0] = -1
        
        # Get top recommendations
        top_indices = np.argsort(recommendations)[::-1][:n]
        
        results = []
        for idx in top_indices:
            if recommendations[idx] > 0:
                results.append({
                    'item_id': self.item_ids[idx],
                    'score': float(recommendations[idx]),
                    'method': 'item_based_cf'
                })
        
        return results[:n]

