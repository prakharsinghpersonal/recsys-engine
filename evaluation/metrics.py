"""
Evaluation Metrics for Recommendation Systems
"""
import numpy as np
from typing import List, Dict, Set
from collections import defaultdict

class RecommendationMetrics:
    """Metrics for evaluating recommendation systems"""
    
    @staticmethod
    def precision_at_k(recommended_items: List[str], 
                      relevant_items: Set[str], 
                      k: int) -> float:
        """
        Calculate Precision@K
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: Set of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Precision@K score
        """
        if k == 0 or len(recommended_items) == 0:
            return 0.0
        
        top_k = recommended_items[:k]
        relevant_recommended = len([item for item in top_k if item in relevant_items])
        return relevant_recommended / min(k, len(recommended_items))
    
    @staticmethod
    def recall_at_k(recommended_items: List[str], 
                    relevant_items: Set[str], 
                    k: int) -> float:
        """
        Calculate Recall@K
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: Set of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            Recall@K score
        """
        if len(relevant_items) == 0:
            return 0.0
        
        top_k = recommended_items[:k]
        relevant_recommended = len([item for item in top_k if item in relevant_items])
        return relevant_recommended / len(relevant_items)
    
    @staticmethod
    def f1_at_k(recommended_items: List[str], 
                relevant_items: Set[str], 
                k: int) -> float:
        """
        Calculate F1-Score@K
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: Set of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            F1-Score@K
        """
        precision = RecommendationMetrics.precision_at_k(recommended_items, relevant_items, k)
        recall = RecommendationMetrics.recall_at_k(recommended_items, relevant_items, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def mean_average_precision(recommended_items: List[str], 
                              relevant_items: Set[str]) -> float:
        """
        Calculate Mean Average Precision (MAP)
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: Set of relevant item IDs
            
        Returns:
            MAP score
        """
        if len(relevant_items) == 0:
            return 0.0
        
        relevant_count = 0
        precision_sum = 0.0
        
        for i, item in enumerate(recommended_items):
            if item in relevant_items:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / len(relevant_items)
    
    @staticmethod
    def ndcg_at_k(recommended_items: List[str], 
                  relevant_items: Set[str], 
                  k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain@K
        
        Args:
            recommended_items: List of recommended item IDs
            relevant_items: Set of relevant item IDs
            k: Number of top recommendations to consider
            
        Returns:
            NDCG@K score
        """
        def dcg(relevance_scores: List[float]) -> float:
            """Calculate Discounted Cumulative Gain"""
            return sum(score / np.log2(i + 2) for i, score in enumerate(relevance_scores))
        
        top_k = recommended_items[:k]
        relevance_scores = [1.0 if item in relevant_items else 0.0 for item in top_k]
        
        dcg_score = dcg(relevance_scores)
        
        # Ideal DCG (all relevant items at the top)
        ideal_scores = [1.0] * min(len(relevant_items), k)
        ideal_dcg = dcg(ideal_scores)
        
        if ideal_dcg == 0:
            return 0.0
        
        return dcg_score / ideal_dcg
    
    @staticmethod
    def evaluate_recommendations(predictions: Dict[str, List[str]], 
                                 ground_truth: Dict[str, Set[str]], 
                                 k: int = 10) -> Dict[str, float]:
        """
        Evaluate recommendations across all users
        
        Args:
            predictions: Dictionary mapping user_id to list of recommended items
            ground_truth: Dictionary mapping user_id to set of relevant items
            k: Number of top recommendations to consider
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'precision': [],
            'recall': [],
            'f1': [],
            'map': [],
            'ndcg': []
        }
        
        for user_id in predictions:
            if user_id not in ground_truth:
                continue
            
            recommended = predictions[user_id]
            relevant = ground_truth[user_id]
            
            metrics['precision'].append(
                RecommendationMetrics.precision_at_k(recommended, relevant, k)
            )
            metrics['recall'].append(
                RecommendationMetrics.recall_at_k(recommended, relevant, k)
            )
            metrics['f1'].append(
                RecommendationMetrics.f1_at_k(recommended, relevant, k)
            )
            metrics['map'].append(
                RecommendationMetrics.mean_average_precision(recommended, relevant)
            )
            metrics['ndcg'].append(
                RecommendationMetrics.ndcg_at_k(recommended, relevant, k)
            )
        
        # Calculate mean metrics
        return {
            'precision@k': np.mean(metrics['precision']),
            'recall@k': np.mean(metrics['recall']),
            'f1@k': np.mean(metrics['f1']),
            'map': np.mean(metrics['map']),
            'ndcg@k': np.mean(metrics['ndcg']),
            'n_users': len(metrics['precision'])
        }
    
    @staticmethod
    def print_metrics(metrics: Dict[str, float], title: str = "Recommendation Evaluation"):
        """
        Print evaluation metrics in a formatted way
        
        Args:
            metrics: Dictionary of metrics
            title: Title for the metrics display
        """
        print(f"\n{'='*60}")
        print(f"{title}")
        print(f"{'='*60}")
        
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key:20s}: {value:.4f}")
            else:
                print(f"{key:20s}: {value}")
        
        print(f"{'='*60}\n")

