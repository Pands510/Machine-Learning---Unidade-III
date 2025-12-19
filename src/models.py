"""
Módulo com definição de todos os modelos de machine learning.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import warnings
import yaml

# Scikit-learn models
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

# Modelos de ensemble personalizados
from sklearn.ensemble import VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor

class ModelFactory:
    """Fábrica para criação de modelos de machine learning"""
    
    def __init__(self, config_path: str = "config/model_params.yaml"):
        """Inicializa a fábrica de modelos com configurações"""
        self.config = self._load_config(config_path)
        self.models = {}
        self.model_info = {}
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações do arquivo YAML"""
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    
    def create_model(self, model_name: str, problem_type: str = 'classification', **kwargs) -> Any:
        """
        Cria uma instância de modelo específico
        
        Args:
            model_name: Nome do modelo (ex: 'random_forest', 'xgboost')
            problem_type: 'classification' ou 'regression'
            **kwargs: Parâmetros adicionais para o modelo
            
        Returns:
            Instância do modelo sklearn/outro
        """
        print(f"🛠️  Criando modelo: {model_name} ({problem_type})")
        
        # Obter parâmetros padrão do config
        model_params = self.config['models'].get(model_name, {}).copy()
        
        # Sobrescrever com kwargs se fornecidos
        if kwargs:
            model_params.update(kwargs)
        
        # Remover parâmetros específicos de validação cruzada
        model_params.pop('cv_params', None)
        
        # Criar modelo baseado no tipo de problema
        if problem_type == 'classification':
            model = self._create_classification_model(model_name, model_params)
        elif problem_type == 'regression':
            model = self._create_regression_model(model_name, model_params)
        else:
            raise ValueError(f"Tipo de problema '{problem_type}' não suportado")
        
        # Armazenar informações do modelo
        self.model_info[model_name] = {
            'type': problem_type,
            'params': model_params,
            'created_at': pd.Timestamp.now()
        }
        
        self.models[model_name] = model
        return model
    
    def _create_classification_model(self, model_name: str, params: Dict) -> Any:
        """Cria modelos de classificação"""
        model_mapping = {
            'logistic_regression': LogisticRegression,
            'random_forest': RandomForestClassifier,
            'decision_tree': DecisionTreeClassifier,
            'gradient_boosting': GradientBoostingClassifier,
            'adaboost': AdaBoostClassifier,
            'extra_trees': ExtraTreesClassifier,
            'svm': SVC,
            'knn': KNeighborsClassifier,
            'naive_bayes': GaussianNB,
            'neural_network': MLPClassifier,
            'xgboost': XGBClassifier,
            'lightgbm': LGBMClassifier,
            'catboost': CatBoostClassifier
        }
        
        if model_name not in model_mapping:
            raise ValueError(f"Modelo de classificação '{model_name}' não suportado")
        
        ModelClass = model_mapping[model_name]
        
        # Configurações específicas para cada modelo
        if model_name == 'catboost':
            params.setdefault('verbose', 0)
            params.setdefault('allow_writing_files', False)
        
        elif model_name == 'neural_network':
            params.setdefault('early_stopping', True)
            params.setdefault('random_state', 42)
        
        return ModelClass(**params)
    
    def _create_regression_model(self, model_name: str, params: Dict) -> Any:
        """Cria modelos de regressão"""
        model_mapping = {
            'linear_regression': LinearRegression,
            'ridge': Ridge,
            'lasso': Lasso,
            'elastic_net': ElasticNet,
            'random_forest': RandomForestRegressor,
            'decision_tree': DecisionTreeRegressor,
            'gradient_boosting': GradientBoostingRegressor,
            'adaboost': AdaBoostRegressor,
            'extra_trees': ExtraTreesRegressor,
            'svm': SVR,
            'knn': KNeighborsRegressor,
            'neural_network': MLPRegressor,
            'xgboost': XGBRegressor,
            'lightgbm': LGBMRegressor,
            'catboost': CatBoostRegressor
        }
        
        if model_name not in model_mapping:
            raise ValueError(f"Modelo de regressão '{model_name}' não suportado")
        
        ModelClass = model_mapping[model_name]
        
        return ModelClass(**params)
    
    def create_ensemble_model(self, models: List[Tuple[str, Any]], 
                            ensemble_type: str = 'voting',
                            problem_type: str = 'classification',
                            **kwargs) -> Any:
        """
        Cria um modelo ensemble
        
        Args:
            models: Lista de tuplas (nome, modelo)
            ensemble_type: 'voting', 'stacking'
            problem_type: 'classification' ou 'regression'
            **kwargs: Parâmetros adicionais
            
        Returns:
            Modelo ensemble
        """
        print(f"🤝 Criando ensemble {ensemble_type} com {len(models)} modelos")
        
        estimators = [(name, model) for name, model in models]
        
        if ensemble_type == 'voting':
            if problem_type == 'classification':
                ensemble = VotingClassifier(
                    estimators=estimators,
                    voting='soft',  # soft voting para probabilidades
                    **kwargs
                )
            else:
                ensemble = VotingRegressor(
                    estimators=estimators,
                    **kwargs
                )
        
        elif ensemble_type == 'stacking':
            # Usar o último modelo como meta-modelo
            base_models = estimators[:-1]
            meta_model = estimators[-1][1]
            
            if problem_type == 'classification':
                ensemble = StackingClassifier(
                    estimators=base_models,
                    final_estimator=meta_model,
                    cv=5,
                    **kwargs
                )
            else:
                ensemble = StackingRegressor(
                    estimators=base_models,
                    final_estimator=meta_model,
                    cv=5,
                    **kwargs
                )
        
        else:
            raise ValueError(f"Tipo de ensemble '{ensemble_type}' não suportado")
        
        ensemble_name = f"{ensemble_type}_ensemble"
        self.models[ensemble_name] = ensemble
        
        self.model_info[ensemble_name] = {
            'type': problem_type,
            'ensemble_type': ensemble_type,
            'base_models': [name for name, _ in models],
            'params': kwargs,
            'created_at': pd.Timestamp.now()
        }
        
        return ensemble
    
    def get_hyperparameter_grid(self, model_name: str) -> Dict:
        """Retorna grade de hiperparâmetros para busca em grid"""
        if model_name not in self.config['models']:
            warnings.warn(f"Modelo {model_name} não encontrado no config")
            return {}
        
        return self.config['models'][model_name].get('cv_params', {})
    
    def get_all_models(self, problem_type: str = 'classification') -> Dict:
        """Retorna todos os modelos configurados para um tipo de problema"""
        available_models = {}
        
        if problem_type == 'classification':
            classification_models = [
                'logistic_regression', 'random_forest', 'decision_tree',
                'gradient_boosting', 'svm', 'knn', 'naive_bayes',
                'neural_network', 'xgboost', 'lightgbm', 'catboost'
            ]
            
            for model_name in classification_models:
                if model_name in self.config['models']:
                    available_models[model_name] = self.create_model(model_name, problem_type)
        
        elif problem_type == 'regression':
            regression_models = [
                'linear_regression', 'ridge', 'lasso', 'elastic_net',
                'random_forest', 'gradient_boosting', 'svm', 'knn',
                'neural_network', 'xgboost', 'lightgbm', 'catboost'
            ]
            
            for model_name in regression_models:
                if model_name in self.config['models']:
                    available_models[model_name] = self.create_model(model_name, problem_type)
        
        return available_models
    
    def save_model(self, model, model_name: str, path: str) -> None:
        """Salva um modelo em disco"""
        import joblib
        import os
        
        # Criar diretório se não existir
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Salvar modelo
        joblib.dump(model, path)
        
        # Salvar informações do modelo
        info_path = path.replace('.pkl', '_info.json')
        if model_name in self.model_info:
            import json
            with open(info_path, 'w') as f:
                json.dump(self.model_info[model_name], f, indent=2, default=str)
        
        print(f"💾 Modelo {model_name} salvo em: {path}")
    
    def load_model(self, model_path: str) -> Any:
        """Carrega um modelo do disco"""
        import joblib
        
        model = joblib.load(model_path)
        print(f"📂 Modelo carregado de: {model_path}")
        
        return model