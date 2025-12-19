"""
Módulo para treinamento e validação de modelos.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import warnings
import yaml
import joblib
import os
from datetime import datetime

# Scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, clone

# Progress bars
from tqdm import tqdm

# Modelos customizados
from .models import ModelFactory

class ModelTrainer:
    """Classe para treinamento e validação de modelos"""
    
    def __init__(self, config_path: str = "config/experiment_config.yaml"):
        """Inicializa o treinador com configurações"""
        self.config = self._load_config(config_path)
        self.model_factory = ModelFactory()
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = -np.inf
        self.history = []
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações do arquivo YAML"""
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    
    def train_test_split(self, X: pd.DataFrame, y: pd.Series,
                        test_size: float = 0.2, 
                        val_size: float = 0.15,
                        random_state: int = 42,
                        stratify: bool = True) -> Tuple:
        """
        Divide os dados em treino, validação e teste
        
        Args:
            X: Features
            y: Target
            test_size: Proporção para teste
            val_size: Proporção para validação (do treino restante)
            random_state: Semente aleatória
            stratify: Se deve estratificar (para classificação)
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        print("📊 Dividindo dados em treino/validação/teste...")
        
        # Primeira divisão: treino+val / teste
        if stratify and y is not None:
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, 
                test_size=test_size,
                random_state=random_state,
                stratify=y
            )
        else:
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=random_state
            )
        
        # Segunda divisão: treino / validação
        if stratify and y_temp is not None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size,
                random_state=random_state,
                stratify=y_temp
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size,
                random_state=random_state
            )
        
        print(f"✅ Dados divididos:")
        print(f"   Treino: {X_train.shape[0]:,} amostras")
        print(f"   Validação: {X_val.shape[0]:,} amostras")
        print(f"   Teste: {X_test.shape[0]:,} amostras")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame = None, y_val: pd.Series = None,
                   model_name: str = None) -> Dict:
        """
        Treina um único modelo
        
        Args:
            model: Modelo a ser treinado
            X_train, y_train: Dados de treino
            X_val, y_val: Dados de validação (opcional)
            model_name: Nome do modelo para identificação
            
        Returns:
            Dicionário com resultados do treinamento
        """
        if model_name is None:
            model_name = type(model).__name__
        
        print(f"🚀 Treinando modelo: {model_name}")
        
        # Treinar modelo
        start_time = datetime.now()
        model.fit(X_train, y_train)
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Avaliar no treino
        y_train_pred = model.predict(X_train)
        train_metrics = self._calculate_metrics(y_train, y_train_pred, model)
        
        # Avaliar na validação (se disponível)
        val_metrics = {}
        if X_val is not None and y_val is not None:
            y_val_pred = model.predict(X_val)
            val_metrics = self._calculate_metrics(y_val, y_val_pred, model)
        
        # Salvar resultados
        results = {
            'model_name': model_name,
            'model': model,
            'training_time': training_time,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'trained_at': datetime.now(),
            'n_features': X_train.shape[1],
            'n_samples': X_train.shape[0]
        }
        
        # Atualizar melhor modelo
        if val_metrics and 'f1' in val_metrics:  # para classificação
            score = val_metrics['f1']
        elif val_metrics and 'r2' in val_metrics:  # para regressão
            score = val_metrics['r2']
        else:
            score = train_metrics.get('accuracy', train_metrics.get('r2', -np.inf))
        
        if score > self.best_score:
            self.best_score = score
            self.best_model = model
            print(f"🏆 Novo melhor modelo: {model_name} (score: {score:.4f})")
        
        # Armazenar modelo e resultados
        self.models[model_name] = model
        self.results[model_name] = results
        
        # Adicionar ao histórico
        self.history.append({
            'timestamp': datetime.now(),
            'model': model_name,
            'score': score,
            'training_time': training_time
        })
        
        print(f"✅ {model_name} treinado em {training_time:.2f}s")
        
        return results
    
    def hyperparameter_tuning(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                            param_grid: Dict, model_name: str = None,
                            cv: int = 5, scoring: str = 'f1',
                            n_iter: int = 50, search_type: str = 'grid') -> Dict:
        """
        Realiza otimização de hiperparâmetros
        
        Args:
            model: Modelo base
            X_train, y_train: Dados de treino
            param_grid: Grade de hiperparâmetros
            model_name: Nome do modelo
            cv: Número de folds para cross-validation
            scoring: Métrica para otimização
            n_iter: Número de iterações para RandomizedSearchCV
            search_type: 'grid' ou 'random'
            
        Returns:
            Dicionário com resultados da otimização
        """
        if model_name is None:
            model_name = type(model).__name__
        
        print(f"🎯 Otimizando hiperparâmetros para {model_name} ({search_type} search)")
        
        if search_type == 'grid':
            search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=1
            )
        elif search_type == 'random':
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                verbose=1,
                random_state=42
            )
        else:
            raise ValueError(f"Tipo de busca '{search_type}' não suportado")
        
        # Executar busca
        start_time = datetime.now()
        search.fit(X_train, y_train)
        tuning_time = (datetime.now() - start_time).total_seconds()
        
        # Resultados
        best_model = search.best_estimator_
        best_params = search.best_params_
        best_score = search.best_score_
        cv_results = pd.DataFrame(search.cv_results_)
        
        print(f"✅ Otimização concluída em {tuning_time:.2f}s")
        print(f"   Melhores parâmetros: {best_params}")
        print(f"   Melhor score ({scoring}): {best_score:.4f}")
        
        results = {
            'best_model': best_model,
            'best_params': best_params,
            'best_score': best_score,
            'cv_results': cv_results,
            'search_type': search_type,
            'tuning_time': tuning_time,
            'scoring': scoring,
            'cv': cv
        }
        
        return results
    
    def cross_validate(self, model, X: pd.DataFrame, y: pd.Series,
                      cv: int = 5, scoring: List[str] = None,
                      model_name: str = None) -> Dict:
        """
        Realiza cross-validation completa
        
        Args:
            model: Modelo a ser validado
            X, y: Dados completos
            cv: Número de folds
            scoring: Lista de métricas para avaliação
            model_name: Nome do modelo
            
        Returns:
            Dicionário com resultados da validação cruzada
        """
        if model_name is None:
            model_name = type(model).__name__
        
        print(f"🔁 Realizando {cv}-fold cross-validation para {model_name}")
        
        if scoring is None:
            # Determinar métricas baseadas no tipo de problema
            if len(np.unique(y)) < 10:  # classificação
                scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            else:  # regressão
                scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']
        
        # Configurar estratégia de cross-validation
        if len(np.unique(y)) < 10:  # classificação estratificada
            cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        else:  # regressão normal
            cv_strategy = KFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Calcular scores para cada métrica
        cv_scores = {}
        cv_details = {}
        
        for metric in scoring:
            try:
                scores = cross_val_score(model, X, y, 
                                       cv=cv_strategy, 
                                       scoring=metric,
                                       n_jobs=-1)
                cv_scores[metric] = {
                    'mean': np.mean(scores),
                    'std': np.std(scores),
                    'scores': scores.tolist()
                }
            except Exception as e:
                print(f"⚠️  Não foi possível calcular {metric}: {str(e)}")
                cv_scores[metric] = None
        
        # Calcular previsões out-of-fold
        oof_predictions = np.zeros(len(y))
        oof_probas = None
        
        if hasattr(model, 'predict_proba'):
            oof_probas = np.zeros((len(y), len(np.unique(y))))
        
        for fold, (train_idx, val_idx) in enumerate(cv_strategy.split(X, y)):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
            
            # Clone e treinar modelo
            fold_model = clone(model)
            fold_model.fit(X_train_fold, y_train_fold)
            
            # Previsões no fold de validação
            oof_predictions[val_idx] = fold_model.predict(X_val_fold)
            
            if oof_probas is not None:
                oof_probas[val_idx] = fold_model.predict_proba(X_val_fold)
        
        # Métricas agregadas nas previsões OOF
        oof_metrics = self._calculate_metrics(y, oof_predictions, model)
        
        results = {
            'model_name': model_name,
            'cv_scores': cv_scores,
            'oof_predictions': oof_predictions,
            'oof_probas': oof_probas if oof_probas is not None else None,
            'oof_metrics': oof_metrics,
            'cv_strategy': type(cv_strategy).__name__,
            'n_folds': cv,
            'scoring_metrics': scoring
        }
        
        # Mostrar resumo
        print(f"✅ Cross-validation concluída")
        for metric, scores in cv_scores.items():
            if scores is not None:
                print(f"   {metric}: {scores['mean']:.4f} (±{scores['std']:.4f})")
        
        return results
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: pd.DataFrame = None, y_val: pd.Series = None,
                        problem_type: str = 'classification',
                        use_hyperparameter_tuning: bool = False) -> Dict:
        """
        Treina todos os modelos configurados
        
        Args:
            X_train, y_train: Dados de treino
            X_val, y_val: Dados de validação
            problem_type: Tipo de problema
            use_hyperparameter_tuning: Se deve otimizar hiperparâmetros
            
        Returns:
            Dicionário com todos os resultados
        """
        print("=" * 60)
        print(f"🚀 INICIANDO TREINAMENTO DE TODOS OS MODELOS ({problem_type})")
        print("=" * 60)
        
        # Obter todos os modelos configurados
        models_to_train = self.config['experiment']['models_to_run']
        all_results = {}
        
        for model_name in tqdm(models_to_train, desc="Treinando modelos"):
            try:
                # Criar modelo
                model = self.model_factory.create_model(model_name, problem_type)
                
                # Otimização de hiperparâmetros (se habilitado)
                if use_hyperparameter_tuning and self.config['experiment']['training']['use_grid_search']:
                    param_grid = self.model_factory.get_hyperparameter_grid(model_name)
                    
                    if param_grid:
                        tuning_results = self.hyperparameter_tuning(
                            model=model,
                            X_train=X_train,
                            y_train=y_train,
                            param_grid=param_grid,
                            model_name=model_name,
                            cv=self.config['experiment']['training']['grid_search_cv'],
                            scoring=self.config['experiment']['training']['scoring'],
                            search_type='grid'
                        )
                        
                        model = tuning_results['best_model']
                        all_results[f"{model_name}_tuning"] = tuning_results
                
                # Treinar modelo
                results = self.train_model(
                    model=model,
                    X_train=X_train,
                    y_train=y_train,
                    X_val=X_val,
                    y_val=y_val,
                    model_name=model_name
                )
                
                # Cross-validation (se habilitado)
                if self.config['experiment']['validation']['use_cross_validation']:
                    cv_results = self.cross_validate(
                        model=model,
                        X=X_train,
                        y=y_train,
                        cv=self.config['experiment']['validation']['cv_folds'],
                        model_name=model_name
                    )
                    results['cv_results'] = cv_results
                
                all_results[model_name] = results
                
            except Exception as e:
                print(f"❌ Erro ao treinar {model_name}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        print("=" * 60)
        print("✅ TREINAMENTO CONCLUÍDO")
        print("=" * 60)
        
        # Comparar modelos
        comparison = self.compare_models(all_results)
        all_results['comparison'] = comparison
        
        return all_results
    
    def compare_models(self, results: Dict) -> pd.DataFrame:
        """Compara o desempenho de todos os modelos treinados"""
        comparison_data = []
        
        for model_name, model_results in results.items():
            if 'train_metrics' not in model_results:
                continue
            
            train_metrics = model_results['train_metrics']
            val_metrics = model_results.get('val_metrics', {})
            
            row = {
                'model': model_name,
                'training_time': model_results.get('training_time', np.nan),
                'n_features': model_results.get('n_features', np.nan),
                'n_samples': model_results.get('n_samples', np.nan)
            }
            
            # Adicionar métricas de treino
            for metric, value in train_metrics.items():
                row[f'train_{metric}'] = value
            
            # Adicionar métricas de validação
            for metric, value in val_metrics.items():
                row[f'val_{metric}'] = value
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Ordenar pela métrica principal
        primary_metric = self.config['experiment']['comparison_metric']
        val_metric_col = f'val_{primary_metric}'
        
        if val_metric_col in comparison_df.columns:
            comparison_df = comparison_df.sort_values(val_metric_col, ascending=False)
        elif f'train_{primary_metric}' in comparison_df.columns:
            comparison_df = comparison_df.sort_values(f'train_{primary_metric}', ascending=False)
        
        print("\n🏆 COMPARAÇÃO DE MODELOS")
        print(comparison_df[['model', 'training_time', 
                           val_metric_col if val_metric_col in comparison_df.columns else f'train_{primary_metric}']].head())
        
        return comparison_df
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: pd.Series, 
                          model: Any = None) -> Dict:
        """Calcula métricas de avaliação baseadas no tipo de problema"""
        metrics = {}
        
        # Determinar tipo de problema
        if len(np.unique(y_true)) < 10:  # Classificação
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # AUC-ROC (se o modelo fornece probabilidades)
            if hasattr(model, 'predict_proba'):
                try:
                    y_proba = model.predict_proba(y_true.values.reshape(-1, 1) if len(y_true.shape) == 1 else y_true)
                    if y_proba.shape[1] == 2:  # binário
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                    else:  # multiclasse
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
                except:
                    metrics['roc_auc'] = np.nan
        
        else:  # Regressão
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['r2'] = r2_score(y_true, y_pred)
        
        return metrics
    
    def save_training_results(self, output_dir: str = "results/training") -> None:
        """Salva todos os resultados do treinamento"""
        import json
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Salvar resultados em JSON
        results_path = os.path.join(output_dir, f"training_results_{timestamp}.json")
        
        # Converter para formato serializável
        serializable_results = {}
        for model_name, results in self.results.items():
            serializable_results[model_name] = {
                k: (v if not hasattr(v, '__dict__') else str(type(v)))
                for k, v in results.items()
            }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        
        # Salvar modelos
        models_dir = os.path.join(output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            model_path = os.path.join(models_dir, f"{model_name}_{timestamp}.pkl")
            joblib.dump(model, model_path)
        
        # Salvar comparação
        if hasattr(self, 'comparison_df') and self.comparison_df is not None:
            comparison_path = os.path.join(output_dir, f"model_comparison_{timestamp}.csv")
            self.comparison_df.to_csv(comparison_path, index=False)
        
        print(f"💾 Resultados salvos em: {output_dir}")