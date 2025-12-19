"""
Módulo para engenharia de features.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import warnings
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
from scipy import stats

class FeatureEngineer:
    """Classe para engenharia de features"""
    
    def __init__(self):
        self.feature_importance = {}
        self.pca_model = None
        
    def create_temporal_features(self, df: pd.DataFrame, 
                               datetime_cols: List[str]) -> pd.DataFrame:
        """Cria features temporais a partir de colunas de data"""
        df_engineered = df.copy()
        
        for col in datetime_cols:
            if col in df.columns:
                # Converter para datetime se necessário
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    df_engineered[col] = pd.to_datetime(df[col], errors='coerce')
                
                # Extrair componentes temporais
                df_engineered[f'{col}_year'] = df_engineered[col].dt.year
                df_engineered[f'{col}_month'] = df_engineered[col].dt.month
                df_engineered[f'{col}_day'] = df_engineered[col].dt.day
                df_engineered[f'{col}_hour'] = df_engineered[col].dt.hour
                df_engineered[f'{col}_minute'] = df_engineered[col].dt.minute
                df_engineered[f'{col}_dayofweek'] = df_engineered[col].dt.dayofweek
                df_engineered[f'{col}_quarter'] = df_engineered[col].dt.quarter
                df_engineered[f'{col}_is_weekend'] = df_engineered[col].dt.dayofweek >= 5
                
                # Features cíclicas
                df_engineered[f'{col}_month_sin'] = np.sin(2 * np.pi * df_engineered[f'{col}_month']/12)
                df_engineered[f'{col}_month_cos'] = np.cos(2 * np.pi * df_engineered[f'{col}_month']/12)
                df_engineered[f'{col}_dayofweek_sin'] = np.sin(2 * np.pi * df_engineered[f'{col}_dayofweek']/7)
                df_engineered[f'{col}_dayofweek_cos'] = np.cos(2 * np.pi * df_engineered[f'{col}_dayofweek']/7)
                
                # Remover coluna original se especificado
                df_engineered = df_engineered.drop(columns=[col])
        
        return df_engineered
    
    def create_interaction_features(self, df: pd.DataFrame, 
                                  numeric_cols: List[str]) -> pd.DataFrame:
        """Cria features de interação entre variáveis numéricas"""
        df_engineered = df.copy()
        
        # Criar interações entre as top N features mais importantes
        if len(numeric_cols) > 1:
            # Interações multiplicativas
            for i in range(len(numeric_cols)):
                for j in range(i+1, len(numeric_cols)):
                    col1, col2 = numeric_cols[i], numeric_cols[j]
                    df_engineered[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                    df_engineered[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-10)  # evitar divisão por zero
        
        return df_engineered
    
    def create_polynomial_features(self, df: pd.DataFrame,
                                 numeric_cols: List[str],
                                 degree: int = 2) -> pd.DataFrame:
        """Cria features polinomiais"""
        df_engineered = df.copy()
        
        for col in numeric_cols:
            if col in df.columns:
                for d in range(2, degree + 1):
                    df_engineered[f'{col}^{d}'] = df[col] ** d
        
        return df_engineered
    
    def create_statistical_features(self, df: pd.DataFrame,
                                  group_cols: List[str],
                                  agg_cols: List[str]) -> pd.DataFrame:
        """Cria features estatísticas agrupadas"""
        df_engineered = df.copy()
        
        if group_cols and agg_cols:
            for group in group_cols:
                if group in df.columns:
                    for agg_col in agg_cols:
                        if agg_col in df.columns:
                            # Estatísticas por grupo
                            group_stats = df.groupby(group)[agg_col].agg([
                                'mean', 'std', 'min', 'max', 'median'
                            ]).add_prefix(f'{agg_col}_by_{group}_')
                            
                            # Renomear colunas
                            group_stats.columns = [f'{agg_col}_by_{group}_{stat}' 
                                                 for stat in ['mean', 'std', 'min', 'max', 'median']]
                            
                            df_engineered = df_engineered.merge(
                                group_stats, 
                                left_on=group,
                                right_index=True,
                                how='left'
                            )
        
        return df_engineered
    
    def create_rolling_features(self, df: pd.DataFrame,
                              numeric_cols: List[str],
                              datetime_col: str = None,
                              window_sizes: List[int] = [3, 7, 30]) -> pd.DataFrame:
        """Cria features rolling/window se houver dados temporais ordenados"""
        df_engineered = df.copy()
        
        if datetime_col and datetime_col in df.columns:
            # Ordenar por data
            df_sorted = df.sort_values(datetime_col).reset_index(drop=True)
            
            for col in numeric_cols:
                if col in df.columns:
                    for window in window_sizes:
                        # Rolling statistics
                        df_engineered[f'{col}_rolling_mean_{window}'] = (
                            df_sorted[col].rolling(window=window, min_periods=1).mean()
                        )
                        df_engineered[f'{col}_rolling_std_{window}'] = (
                            df_sorted[col].rolling(window=window, min_periods=1).std()
                        )
                        df_engineered[f'{col}_rolling_min_{window}'] = (
                            df_sorted[col].rolling(window=window, min_periods=1).min()
                        )
                        df_engineered[f'{col}_rolling_max_{window}'] = (
                            df_sorted[col].rolling(window=window, min_periods=1).max()
                        )
        
        return df_engineered
    
    def select_best_features(self, X: pd.DataFrame, y: pd.Series,
                           method: str = 'f_classif',
                           k: int = 50) -> Tuple:
        """Seleciona as k melhores features"""
        if method == 'f_classif':
            selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
        elif method == 'mutual_info':
            selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
        else:
            raise ValueError(f"Método {method} não suportado")
        
        X_selected = selector.fit_transform(X, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        feature_scores = selector.scores_[selected_indices]
        
        self.feature_importance = dict(zip(selected_features, feature_scores))
        
        return X_selected, selected_features, feature_scores
    
    def apply_pca(self, X: pd.DataFrame, n_components: float = 0.95,
                whiten: bool = False) -> Tuple:
        """Aplica PCA para redução de dimensionalidade"""
        self.pca_model = PCA(n_components=n_components, whiten=whiten)
        X_pca = self.pca_model.fit_transform(X)
        
        explained_variance = self.pca_model.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        pca_info = {
            'n_components': X_pca.shape[1],
            'explained_variance_ratio': explained_variance.tolist(),
            'cumulative_variance': cumulative_variance.tolist(),
            'original_variance_preserved': cumulative_variance[-1]
        }
        
        return X_pca, pca_info
    
    def create_all_features(self, df: pd.DataFrame, config: Dict) -> pd.DataFrame:
        """Cria todas as features baseadas na configuração"""
        print("🏗️  Criando features...")
        
        df_engineered = df.copy()
        feature_info = {}
        
        # 1. Features temporais
        if config.get('create_temporal_features', True):
            datetime_cols = config.get('datetime_columns', [])
            if datetime_cols:
                original_cols = len(df_engineered.columns)
                df_engineered = self.create_temporal_features(df_engineered, datetime_cols)
                new_cols = len(df_engineered.columns) - original_cols
                feature_info['temporal_features'] = new_cols
                print(f"  📅 Criadas {new_cols} features temporais")
        
        # 2. Features polinomiais
        if config.get('create_polynomial_features', False):
            numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
            degree = config.get('polynomial_degree', 2)
            
            original_cols = len(df_engineered.columns)
            df_engineered = self.create_polynomial_features(df_engineered, numeric_cols, degree)
            new_cols = len(df_engineered.columns) - original_cols
            feature_info['polynomial_features'] = new_cols
            print(f"  📈 Criadas {new_cols} features polinomiais")
        
        # 3. Features de interação
        if config.get('create_interaction_features', False):
            numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
            
            original_cols = len(df_engineered.columns)
            df_engineered = self.create_interaction_features(df_engineered, numeric_cols[:10])  # Top 10
            new_cols = len(df_engineered.columns) - original_cols
            feature_info['interaction_features'] = new_cols
            print(f"  🔗 Criadas {new_cols} features de interação")
        
        # 4. Features estatísticas
        if config.get('create_statistical_features', False):
            group_cols = config.get('group_columns', [])
            agg_cols = config.get('aggregate_columns', [])
            
            if group_cols and agg_cols:
                original_cols = len(df_engineered.columns)
                df_engineered = self.create_statistical_features(df_engineered, group_cols, agg_cols)
                new_cols = len(df_engineered.columns) - original_cols
                feature_info['statistical_features'] = new_cols
                print(f"  📊 Criadas {new_cols} features estatísticas")
        
        feature_info['total_features'] = len(df_engineered.columns)
        feature_info['feature_growth'] = len(df_engineered.columns) / len(df.columns)
        
        print(f"✅ Features criadas com sucesso!")
        print(f"   Features originais: {len(df