"""
Helper utility functions
"""
import numpy as np
import pandas as pd
from typing import List, Dict

def generate_sample_data(n_users: int = 1000, 
                        n_items: int = 500, 
                        n_interactions: int = 10000,
                        random_state: int = 42) -> pd.DataFrame:
    """
    Generate sample user activity data for testing
    
    Args:
        n_users: Number of users
        n_items: Number of items
        n_interactions: Number of interactions
        random_state: Random seed
        
    Returns:
        DataFrame with sample user activity data
    """
    np.random.seed(random_state)
    
    data = {
        'user_id': [f'user_{i}' for i in np.random.randint(0, n_users, n_interactions)],
        'item_id': [f'item_{i}' for i in np.random.randint(0, n_items, n_interactions)],
        'rating': np.random.randint(1, 6, n_interactions)  # 1-5 rating scale
    }
    
    df = pd.DataFrame(data)
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['user_id', 'item_id'])
    
    return df

def calculate_coverage(recommendations: Dict[str, List[str]]) -> float:
    """
    Calculate recommendation coverage (fraction of items recommended)
    
    Args:
        recommendations: Dictionary mapping user_id to list of recommended items
        
    Returns:
        Coverage score
    """
    all_recommended_items = set()
    for user_recommendations in recommendations.values():
        all_recommended_items.update(user_recommendations)
    
    return len(all_recommended_items)

def calculate_diversity(recommendations: Dict[str, List[str]]) -> float:
    """
    Calculate recommendation diversity
    
    Args:
        recommendations: Dictionary mapping user_id to list of recommended items
        
    Returns:
        Diversity score (average pairwise similarity)
    """
    # Simple diversity metric: average number of unique items per user
    unique_items_per_user = [len(set(items)) for items in recommendations.values()]
    return np.mean(unique_items_per_user) if unique_items_per_user else 0.0

