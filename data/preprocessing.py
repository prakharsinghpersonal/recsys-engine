"""
Data Preprocessing Utilities for Recommendation Systems
"""
import pandas as pd
import numpy as np
from typing import Optional, Tuple

def load_user_activity_data(filepath: str) -> pd.DataFrame:
    """
    Load user activity data from file
    
    Args:
        filepath: Path to data file (CSV, JSON, etc.)
        
    Returns:
        DataFrame with user activity data
    """
    if filepath.endswith('.csv'):
        return pd.read_csv(filepath)
    elif filepath.endswith('.json'):
        return pd.read_json(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath}")

def preprocess_data(df: pd.DataFrame, 
                   min_user_interactions: int = 5,
                   min_item_interactions: int = 5) -> pd.DataFrame:
    """
    Preprocess user activity data
    
    Args:
        df: Raw user activity data
        min_user_interactions: Minimum interactions per user
        min_item_interactions: Minimum interactions per item
        
    Returns:
        Preprocessed DataFrame
    """
    df = df.copy()
    
    # Filter users with minimum interactions
    user_counts = df['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    df = df[df['user_id'].isin(valid_users)]
    
    # Filter items with minimum interactions
    item_counts = df['item_id'].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    df = df[df['item_id'].isin(valid_items)]
    
    # Handle missing ratings
    if 'rating' in df.columns:
        df['rating'] = df['rating'].fillna(df['rating'].mean())
    else:
        # Binary interaction: rating = 1 if interaction exists
        df['rating'] = 1
    
    return df

def train_test_split(data: pd.DataFrame, 
                    test_size: float = 0.2, 
                    random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets
    
    Args:
        data: User activity data
        test_size: Proportion of data for testing
        random_state: Random seed
        
    Returns:
        Tuple of (train_data, test_data)
    """
    # Group by user and split interactions
    train_data = []
    test_data = []
    
    for user_id, user_data in data.groupby('user_id'):
        n_test = int(len(user_data) * test_size)
        if n_test > 0:
            test_indices = np.random.RandomState(random_state).choice(
                user_data.index, size=n_test, replace=False
            )
            train_indices = user_data.index.difference(test_indices)
            
            train_data.append(user_data.loc[train_indices])
            test_data.append(user_data.loc[test_indices])
        else:
            train_data.append(user_data)
    
    train_df = pd.concat(train_data, ignore_index=True)
    test_df = pd.concat(test_data, ignore_index=True)
    
    return train_df, test_df

def create_ground_truth(test_data: pd.DataFrame) -> dict:
    """
    Create ground truth dictionary from test data
    
    Args:
        test_data: Test dataset
        
    Returns:
        Dictionary mapping user_id to set of relevant item_ids
    """
    ground_truth = {}
    for user_id, user_data in test_data.groupby('user_id'):
        ground_truth[user_id] = set(user_data['item_id'].values)
    return ground_truth

