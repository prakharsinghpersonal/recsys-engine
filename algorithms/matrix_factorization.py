"""
Matrix Factorization Algorithms for Recommendations
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, TruncatedSVD
from typing import List, Dict

class SVDRecommender:
    """Singular Value Decomposition for Recommendations"""
    
    def __init__(self, n_components=50):
        """
        Initialize SVD Recommender
        
        Args:
            n_components: Number of latent factors
        """
        self.n_components = n_components
        self.model = None
        self.user_item_matrix = None
        self.user_ids = None
        self.item_ids = None
        self.user_factors = None
        self.item_factors = None
        
    def fit(self, data: pd.DataFrame):
        """
        Train the SVD model
        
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
        
        # Apply SVD
        self.model = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.user_factors = self.model.fit_transform(self.user_item_matrix.values)
        self.item_factors = self.model.components_.T
        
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
            item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)
            return [
                {'item_id': item_id, 'score': float(score), 'method': 'popularity'}
                for item_id, score in item_popularity.head(n).items()
            ]
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        user_vector = self.user_factors[user_idx]
        
        # Predict ratings for all items
        predictions = np.dot(user_vector, self.item_factors.T)
        
        # Get user's current ratings
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Remove items already rated
        predictions[user_ratings > 0] = -1
        
        # Get top recommendations
        top_indices = np.argsort(predictions)[::-1][:n]
        
        results = []
        for idx in top_indices:
            if predictions[idx] > 0:
                results.append({
                    'item_id': self.item_ids[idx],
                    'score': float(predictions[idx]),
                    'method': 'svd'
                })
        
        return results[:n]


class NMFRecommender:
    """Non-negative Matrix Factorization for Recommendations"""
    
    def __init__(self, n_components=50):
        """
        Initialize NMF Recommender
        
        Args:
            n_components: Number of latent factors
        """
        self.n_components = n_components
        self.model = None
        self.user_item_matrix = None
        self.user_ids = None
        self.item_ids = None
        self.user_factors = None
        self.item_factors = None
        
    def fit(self, data: pd.DataFrame):
        """
        Train the NMF model
        
        Args:
            data: DataFrame with columns ['user_id', 'item_id', 'rating']
        """
        # Create user-item matrix (ensure non-negative)
        self.user_item_matrix = data.pivot_table(
            index='user_id',
            columns='item_id',
            values='rating',
            fill_value=0
        )
        
        # Ensure non-negative values
        self.user_item_matrix = self.user_item_matrix.clip(lower=0)
        
        self.user_ids = self.user_item_matrix.index.values
        self.item_ids = self.user_item_matrix.columns.values
        
        # Apply NMF
        self.model = NMF(n_components=self.n_components, random_state=42, max_iter=200)
        self.user_factors = self.model.fit_transform(self.user_item_matrix.values)
        self.item_factors = self.model.components_.T
        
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
            item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)
            return [
                {'item_id': item_id, 'score': float(score), 'method': 'popularity'}
                for item_id, score in item_popularity.head(n).items()
            ]
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        user_vector = self.user_factors[user_idx]
        
        # Predict ratings for all items
        predictions = np.dot(user_vector, self.item_factors.T)
        
        # Get user's current ratings
        user_ratings = self.user_item_matrix.iloc[user_idx].values
        
        # Remove items already rated
        predictions[user_ratings > 0] = -1
        
        # Get top recommendations
        top_indices = np.argsort(predictions)[::-1][:n]
        
        results = []
        for idx in top_indices:
            if predictions[idx] > 0:
                results.append({
                    'item_id': self.item_ids[idx],
                    'score': float(predictions[idx]),
                    'method': 'nmf'
                })
        
        return results[:n]

