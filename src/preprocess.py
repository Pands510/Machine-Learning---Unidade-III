"""
Módulo de pré-processamento de dados.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
import warnings
from typing import List, Dict, Tuple, Optional
from scipy import stats
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

class DataPreprocessor:
    """Classe para pré-processamento de dados"""
    
    def __init__(self, config_path: str = "config/preprocessing_pipeline.yaml"):
        """Inicializa o pré-processador com configurações"""
        self.config = self._load_config(config_path)
        self.scaler = None
        self.imputer = None
        self.feature_selector = None
        self.pca = None
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações do arquivo YAML"""
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    
    def preprocess_pipeline(self, df: pd.DataFrame, target_col: str = None) -> Tuple:
        """
        Executa o pipeline completo de pré-processamento
        
        Args:
            df: DataFrame de entrada
            target_col: Nome da coluna alvo (se houver)
            
        Returns:
            Tuple: (X_processed, y_processed, preprocessing_info)
        """
        print("🔧 Iniciando pipeline de pré-processamento...")
        
        preprocessing_info = {}
        
        # 1. Separar features e target (se especificado)
        if target_col and target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            is_classification = y.dtype == 'object' or y.nunique() < 10
        else:
            X = df.copy()
            y = None
            is_classification = False
        
        preprocessing_info['original_shape'] = X.shape
        
        # 2. Identificar tipos de colunas
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = X.select_dtypes(include=['datetime64']).columns.tolist()
        
        preprocessing_info['column_types'] = {
            'numeric': numeric_cols,
            'categorical': categorical_cols,
            'datetime': datetime_cols
        }
        
        # 3. Processar cada tipo de coluna
        X_processed = X.copy()
        
        # 3.1. Processar colunas temporais
        if datetime_cols:
            X_processed = self._process_datetime_features(X_processed, datetime_cols)
        
        # 3.2. Tratar valores ausentes
        X_processed, missing_info = self._handle_missing_values(X_processed, numeric_cols, categorical_cols)
        preprocessing_info['missing_values'] = missing_info
        
        # 3.3. Tratar outliers
        X_processed, outlier_info = self._handle_outliers(X_processed, numeric_cols)
        preprocessing_info['outliers'] = outlier_info
        
        # 3.4. Codificar variáveis categóricas
        if categorical_cols:
            X_processed, encoding_info = self._encode_categorical(X_processed, categorical_cols)
            preprocessing_info['encoding'] = encoding_info
        
        # 3.5. Normalizar/Scale
        X_processed, scaling_info = self._normalize_data(X_processed, numeric_cols)
        preprocessing_info['scaling'] = scaling_info
        
        # 3.6. Seleção de features
        X_processed, selection_info = self._select_features(X_processed, y)
        preprocessing_info['feature_selection'] = selection_info
        
        # 3.7. Redução de dimensionalidade (opcional)
        if self.config.get('pca', {}).get('enabled', False):
            X_processed, pca_info = self._apply_pca(X_processed)
            preprocessing_info['pca'] = pca_info
        
        # 4. Balanceamento de classes (se for classificação)
        if y is not None and is_classification:
            X_processed, y, balance_info = self._balance_classes(X_processed, y)
            preprocessing_info['balancing'] = balance_info
        
        preprocessing_info['final_shape'] = X_processed.shape
        preprocessing_info['reduction_percentage'] = 1 - (X_processed.shape[1] / X.shape[1])
        
        print(f"✅ Pré-processamento concluído!")
        print(f"   Dimensões originais: {preprocessing_info['original_shape']}")
        print(f"   Dimensões finais: {preprocessing_info['final_shape']}")
        print(f"   Redução de {preprocessing_info['reduction_percentage']:.1%} nas features")
        
        return X_processed, y, preprocessing_info
    
    def _handle_missing_values(self, X: pd.DataFrame, numeric_cols: List, 
                              categorical_cols: List) -> Tuple:
        """Trata valores ausentes"""
        print("  🔍 Tratando valores ausentes...")
        
        missing_before = X.isnull().sum().sum()
        missing_by_col = X.isnull().sum()
        
        info = {
            'missing_before': missing_before,
            'missing_by_column_before': missing_by_col.to_dict()
        }
        
        # Estratégia para colunas numéricas
        if numeric_cols:
            numeric_strategy = self.config['data']['preprocessing']['missing_values']['strategy']
            
            if numeric_strategy == 'mean':
                imputer = SimpleImputer(strategy='mean')
            elif numeric_strategy == 'median':
                imputer = SimpleImputer(strategy='median')
            elif numeric_strategy == 'knn':
                imputer = KNNImputer(n_neighbors=5)
            else:
                imputer = SimpleImputer(strategy='constant', fill_value=0)
            
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
            self.imputer = imputer
        
        # Estratégia para colunas categóricas
        if categorical_cols:
            cat_strategy = self.config['data']['preprocessing']['missing_values']['categorical_strategy']
            
            if cat_strategy == 'most_frequent':
                for col in categorical_cols:
                    X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 'Unknown')
            else:
                X[categorical_cols] = X[categorical_cols].fillna('Missing')
        
        missing_after = X.isnull().sum().sum()
        info['missing_after'] = missing_after
        info['reduction_percentage'] = (missing_before - missing_after) / missing_before if missing_before > 0 else 1.0
        
        print(f"    Valores ausentes: {missing_before:,} → {missing_after:,} "
              f"({info['reduction_percentage']:.1%} reduzidos)")
        
        return X, info
    
    def _handle_outliers(self, X: pd.DataFrame, numeric_cols: List) -> Tuple:
        """Identifica e trata outliers"""
        print("  📊 Tratando outliers...")
        
        method = self.config['data']['preprocessing']['outlier_detection']['method']
        threshold = self.config['data']['preprocessing']['outlier_detection']['threshold']
        
        outlier_info = {}
        X_clean = X.copy()
        
        if method == 'iqr':
            for col in numeric_cols:
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((X[col] < lower_bound) | (X[col] > upper_bound)).sum()
                
                # Aplicar winsorization
                if outliers > 0:
                    X_clean[col] = np.clip(X[col], lower_bound, upper_bound)
                
                outlier_info[col] = {
                    'outliers_detected': int(outliers),
                    'percentage': outliers / len(X),
                    'lower_bound': float(lower_bound),
                    'upper_bound': float(upper_bound)
                }
        
        elif method == 'zscore':
            for col in numeric_cols:
                z_scores = np.abs(stats.zscore(X[col].fillna(X[col].mean())))
                outliers = (z_scores > threshold).sum()
                
                if outliers > 0:
                    # Substituir outliers pela mediana
                    median_val = X[col].median()
                    X_clean[col] = np.where(z_scores > threshold, median_val, X[col])
                
                outlier_info[col] = {
                    'outliers_detected': int(outliers),
                    'percentage': outliers / len(X),
                    'threshold': threshold
                }
        
        total_outliers = sum(info['outliers_detected'] for info in outlier_info.values())
        print(f"    Total de outliers detectados: {total_outliers:,}")
        
        return X_clean, outlier_info
    
    def _encode_categorical(self, X: pd.DataFrame, categorical_cols: List) -> Tuple:
        """Codifica variáveis categóricas"""
        print("  🔠 Codificando variáveis categóricas...")
        
        method = self.config['data']['preprocessing']['categorical_encoding']['method']
        encoding_info = {}
        
        if method == 'onehot':
            X_encoded = pd.get_dummies(
                X, 
                columns=categorical_cols,
                prefix=categorical_cols,
                drop_first=True
            )
            encoding_info['method'] = 'onehot'
            encoding_info['new_columns'] = [c for c in X_encoded.columns if c not in X.columns]
            
        elif method == 'label':
            X_encoded = X.copy()
            for col in categorical_cols:
                X_encoded[col] = pd.Categorical(X[col]).codes
                encoding_info[col] = {
                    'method': 'label',
                    'mapping': dict(enumerate(pd.Categorical(X[col]).categories))
                }
        
        elif method == 'target':
            # Target encoding (para classificação)
            X_encoded = X.copy()
            # Nota: Requer y, será implementado no pipeline principal
            pass
        
        print(f"    Colunas originais: {len(categorical_cols)}")
        print(f"    Colunas após encoding: {len(encoding_info.get('new_columns', []))}")
        
        return X_encoded, encoding_info
    
    def _normalize_data(self, X: pd.DataFrame, numeric_cols: List) -> Tuple:
        """Normaliza/scale os dados"""
        print("  ⚖️  Normalizando dados...")
        
        method = self.config['data']['preprocessing']['normalization']['method']
        
        if method == 'standard':
            self.scaler = StandardScaler()
            X[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
        elif method == 'minmax':
            self.scaler = MinMaxScaler(
                feature_range=tuple(self.config['data']['preprocessing']['normalization']['feature_range'])
            )
            X[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
        elif method == 'robust':
            self.scaler = RobustScaler()
            X[numeric_cols] = self.scaler.fit_transform(X[numeric_cols])
        
        scaling_info = {
            'method': method,
            'scaler_type': type(self.scaler).__name__,
            'columns_normalized': numeric_cols
        }
        
        return X, scaling_info
    
    def _select_features(self, X: pd.DataFrame, y: pd.Series = None) -> Tuple:
        """Seleciona as melhores features"""
        print("  🎯 Selecionando features...")
        
        method = self.config['data']['preprocessing']['feature_selection']['method']
        threshold = self.config['data']['preprocessing']['feature_selection']['threshold']
        
        original_features = X.shape[1]
        
        if method == 'variance':
            selector = VarianceThreshold(threshold=threshold)
            X_selected = selector.fit_transform(X)
            selected_indices = selector.get_support(indices=True)
            selected_cols = X.columns[selected_indices].tolist()
            
            selection_info = {
                'method': 'variance_threshold',
                'threshold': threshold,
                'selected_features': selected_cols,
                'removed_features': [col for col in X.columns if col not in selected_cols]
            }
            
            X = pd.DataFrame(X_selected, columns=selected_cols)
        
        elif method == 'correlation' and y is not None:
            # Seleção por correlação com o target
            correlations = X.apply(lambda col: col.corr(y) if col.dtype != 'object' else 0)
            high_corr_cols = correlations[abs(correlations) > threshold].index.tolist()
            
            selection_info = {
                'method': 'correlation',
                'threshold': threshold,
                'selected_features': high_corr_cols,
                'removed_features': [col for col in X.columns if col not in high_corr_cols],
                'correlations': correlations.to_dict()
            }
            
            X = X[high_corr_cols]
        
        new_features = X.shape[1]
        reduction = 1 - (new_features / original_features)
        
        print(f"    Features originais: {original_features}")
        print(f"    Features selecionadas: {new_features}")
        print(f"    Redução: {reduction:.1%}")
        
        return X, selection_info
    
    def _balance_classes(self, X: pd.DataFrame, y: pd.Series) -> Tuple:
        """Balanceia classes desbalanceadas"""
        print("  ⚖️  Balanceando classes...")
        
        method = self.config['data']['balancing']['method']
        
        class_distribution_before = y.value_counts().to_dict()
        
        if method == 'smote':
            sampler = SMOTE(
                sampling_strategy=self.config['data']['balancing']['sampling_strategy'],
                k_neighbors=self.config['data']['balancing']['k_neighbors'],
                random_state=42
            )
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            
        elif method == 'random_oversample':
            sampler = RandomOverSampler(
                sampling_strategy=self.config['data']['balancing']['sampling_strategy'],
                random_state=42
            )
            X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        elif method == 'random_undersample':
            sampler = RandomUnderSampler(
                sampling_strategy=self.config['data']['balancing']['sampling_strategy'],
                random_state=42
            )
            X_resampled, y_resampled = sampler.fit_resample(X, y)
        
        else:
            return X, y, {'method': 'none', 'balanced': False}
        
        class_distribution_after = pd.Series(y_resampled).value_counts().to_dict()
        
        balance_info = {
            'method': method,
            'balanced': True,
            'class_distribution_before': class_distribution_before,
            'class_distribution_after': class_distribution_after,
            'samples_before': len(y),
            'samples_after': len(y_resampled)
        }
        
        print(f"    Amostras antes: {len(y):,}")
        print(f"    Amostras depois: {len(y_resampled):,}")
        print(f"    Distribuição antes: {class_distribution_before}")
        print(f"    Distribuição depois: {class_distribution_after}")
        
        return X_resampled, y_resampled, balance_info