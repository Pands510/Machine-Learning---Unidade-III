"""
Módulo para avaliação e interpretação de modelos.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import yaml
import json
import os
from datetime import datetime

# Scikit-learn
from sklearn.metrics import (confusion_matrix, classification_report,
                           roc_curve, auc, precision_recall_curve,
                           mean_squared_error, mean_absolute_error, r2_score)
from sklearn.inspection import permutation_importance, partial_dependence

# SHAP para interpretabilidade
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP não está disponível. Instale com: pip install shap")

# Lime para interpretabilidade local
try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    warnings.warn("LIME não está disponível. Instale com: pip install lime")

class ModelEvaluator:
    """Classe para avaliação e interpretação de modelos"""
    
    def __init__(self, config_path: str = "config/experiment_config.yaml"):
        """Inicializa o avaliador com configurações"""
        self.config = self._load_config(config_path)
        self.results = {}
        self.plots = {}
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações do arquivo YAML"""
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    
    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series,
                      X_train: pd.DataFrame = None, y_train: pd.Series = None,
                      model_name: str = "Model") -> Dict:
        """
        Avalia um modelo no conjunto de teste
        
        Args:
            model: Modelo treinado
            X_test, y_test: Dados de teste
            X_train, y_train: Dados de treino (opcional, para comparação)
            model_name: Nome do modelo
            
        Returns:
            Dicionário com métricas de avaliação
        """
        print(f"📊 Avaliando modelo: {model_name}")
        
        # Fazer previsões
        y_pred = model.predict(X_test)
        y_proba = None
        
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)
        
        # Determinar tipo de problema
        problem_type = 'classification' if len(np.unique(y_test)) < 10 else 'regression'
        
        # Calcular métricas
        metrics = self._calculate_all_metrics(y_test, y_pred, y_proba, problem_type)
        
        # Comparar com treino (se disponível)
        if X_train is not None and y_train is not None:
            y_train_pred = model.predict(X_train)
            train_metrics = self._calculate_all_metrics(y_train, y_train_pred, 
                                                      None, problem_type)
            metrics['train_comparison'] = train_metrics
            
            # Calcular overfitting
            metrics['overfitting_analysis'] = self._analyze_overfitting(
                train_metrics, metrics, problem_type
            )
        
        # Calcular matriz de confusão (para classificação)
        if problem_type == 'classification':
            cm = confusion_matrix(y_test, y_pred)
            metrics['confusion_matrix'] = cm.tolist()
            
            # Relatório de classificação
            report = classification_report(y_test, y_pred, output_dict=True)
            metrics['classification_report'] = report
        
        # Armazenar resultados
        self.results[model_name] = {
            'metrics': metrics,
            'predictions': y_pred.tolist() if isinstance(y_pred, np.ndarray) else y_pred,
            'probabilities': y_proba.tolist() if y_proba is not None else None,
            'problem_type': problem_type,
            'evaluated_at': datetime.now()
        }
        
        print(f"✅ Avaliação concluída para {model_name}")
        print(f"   Métricas principais:")
        
        if problem_type == 'classification':
            print(f"   - Accuracy: {metrics.get('accuracy', 0):.4f}")
            print(f"   - F1-Score: {metrics.get('f1', 0):.4f}")
            if 'roc_auc' in metrics:
                print(f"   - ROC-AUC: {metrics.get('roc_auc', 0):.4f}")
        else:
            print(f"   - RMSE: {metrics.get('rmse', 0):.4f}")
            print(f"   - MAE: {metrics.get('mae', 0):.4f}")
            print(f"   - R²: {metrics.get('r2', 0):.4f}")
        
        return metrics
    
    def _calculate_all_metrics(self, y_true: pd.Series, y_pred: pd.Series,
                             y_proba: np.array, problem_type: str) -> Dict:
        """Calcula todas as métricas relevantes"""
        metrics = {}
        
        if problem_type == 'classification':
            from sklearn.metrics import (accuracy_score, precision_score,
                                       recall_score, f1_score, roc_auc_score,
                                       log_loss)
            
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='weighted')
            metrics['recall'] = recall_score(y_true, y_pred, average='weighted')
            metrics['f1'] = f1_score(y_true, y_pred, average='weighted')
            
            # Métricas por classe
            unique_classes = np.unique(y_true)
            if len(unique_classes) <= 10:  # Para um número razoável de classes
                metrics['precision_per_class'] = precision_score(y_true, y_pred, average=None).tolist()
                metrics['recall_per_class'] = recall_score(y_true, y_pred, average=None).tolist()
                metrics['f1_per_class'] = f1_score(y_true, y_pred, average=None).tolist()
            
            # AUC-ROC
            if y_proba is not None:
                try:
                    if y_proba.shape[1] == 2:  # Binário
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                    else:  # Multiclasse
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
                except:
                    metrics['roc_auc'] = None
            
            # Log Loss
            if y_proba is not None:
                metrics['log_loss'] = log_loss(y_true, y_proba)
        
        else:  # Regressão
            metrics['mse'] = mean_squared_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['r2'] = r2_score(y_true, y_pred)
            
            # Erro percentual absoluto médio (MAPE)
            try:
                mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
                metrics['mape'] = mape
            except:
                metrics['mape'] = None
        
        return metrics
    
    def _analyze_overfitting(self, train_metrics: Dict, test_metrics: Dict,
                           problem_type: str) -> Dict:
        """Analisa overfitting comparando métricas de treino e teste"""
        analysis = {}
        
        if problem_type == 'classification':
            # Diferença de accuracy
            train_acc = train_metrics.get('accuracy', 0)
            test_acc = test_metrics.get('accuracy', 0)
            analysis['accuracy_difference'] = train_acc - test_acc
            analysis['accuracy_overfitting'] = (train_acc - test_acc) > 0.05  # Threshold de 5%
            
            # Diferença de F1
            train_f1 = train_metrics.get('f1', 0)
            test_f1 = test_metrics.get('f1', 0)
            analysis['f1_difference'] = train_f1 - test_f1
            analysis['f1_overfitting'] = (train_f1 - test_f1) > 0.05
        
        else:  # Regressão
            # Diferença de R²
            train_r2 = train_metrics.get('r2', 0)
            test_r2 = test_metrics.get('r2', 0)
            analysis['r2_difference'] = train_r2 - test_r2
            analysis['r2_overfitting'] = (train_r2 - test_r2) > 0.1  # Threshold de 10%
        
        analysis['has_overfitting'] = any([
            analysis.get('accuracy_overfitting', False),
            analysis.get('f1_overfitting', False),
            analysis.get('r2_overfitting', False)
        ])
        
        return analysis
    
    def plot_confusion_matrix(self, y_true: pd.Series, y_pred: pd.Series,
                            model_name: str = "Model",
                            normalize: bool = True) -> plt.Figure:
        """Plota matriz de confusão"""
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                   cmap='Blues', ax=ax)
        
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title(f'Confusion Matrix - {model_name}')
        
        plt.tight_layout()
        
        # Armazenar plot
        self.plots[f'confusion_matrix_{model_name}'] = fig
        
        return fig
    
    def plot_roc_curve(self, y_true: pd.Series, y_proba: np.array,
                      model_name: str = "Model") -> Optional[plt.Figure]:
        """Plota curva ROC"""
        if y_proba is None or y_proba.shape[1] > 10:  # Muitas classes
            print("⚠️  ROC curve não plotada: muitas classes ou probabilidades não disponíveis")
            return None
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Para binário ou multiclasse
        if y_proba.shape[1] == 2:  # Binário
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color='darkorange', lw=2,
                   label=f'ROC curve (AUC = {roc_auc:.2f})')
        
        else:  # Multiclasse (uma curva por classe)
            from sklearn.preprocessing import label_binarize
            from itertools import cycle
            
            # Binarizar as labels
            n_classes = y_proba.shape[1]
            y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))
            
            # Calcular ROC para cada classe
            colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red'])
            
            for i, color in zip(range(n_classes), colors):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                
                ax.plot(fpr, tpr, color=color, lw=1,
                       label=f'Class {i} (AUC = {roc_auc:.2f})')
        
        # Linha diagonal (random classifier)
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve - {model_name}')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Armazenar plot
        self.plots[f'roc_curve_{model_name}'] = fig
        
        return fig
    
    def plot_feature_importance(self, model, X: pd.DataFrame,
                              model_name: str = "Model",
                              method: str = 'permutation',
                              n_repeats: int = 10) -> Optional[plt.Figure]:
        """Plota importância das features"""
        print(f"📈 Calculando importância das features ({method})...")
        
        try:
            if method == 'permutation':
                # Importância por permutação
                result = permutation_importance(
                    model, X, model.predict(X),
                    n_repeats=n_repeats,
                    random_state=42,
                    n_jobs=-1
                )
                importances = result.importances_mean
                std = result.importances_std
            
            elif method == 'builtin':
                # Importância intrínseca do modelo
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    std = np.zeros_like(importances)
                elif hasattr(model, 'coef_'):
                    importances = np.abs(model.coef_.flatten())
                    std = np.zeros_like(importances)
                else:
                    print("⚠️  Modelo não tem atributo de importância de features")
                    return None
            
            else:
                raise ValueError(f"Método '{method}' não suportado")
            
            # Criar DataFrame com importâncias
            feature_names = X.columns.tolist()
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances,
                'std': std
            }).sort_values('importance', ascending=False)
            
            # Plotar top N features
            top_n = min(20, len(importance_df))
            top_features = importance_df.head(top_n)
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            y_pos = np.arange(len(top_features))
            ax.barh(y_pos, top_features['importance'], xerr=top_features['std'],
                   align='center', alpha=0.8)
            
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top_features['feature'])
            ax.invert_yaxis()
            ax.set_xlabel('Feature Importance')
            ax.set_title(f'Feature Importance ({method}) - {model_name}')
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            
            # Armazenar dados e plot
            self.results[model_name]['feature_importance'] = importance_df.to_dict()
            self.plots[f'feature_importance_{model_name}'] = fig
            
            print(f"✅ Importância das features calculada")
            
            return fig
            
        except Exception as e:
            print(f"❌ Erro ao calcular importância das features: {str(e)}")
            return None
    
    def analyze_with_shap(self, model, X: pd.DataFrame, 
                         model_name: str = "Model",
                         sample_size: int = 1000) -> Optional[Dict]:
        """Analisa o modelo usando SHAP"""
        if not SHAP_AVAILABLE:
            print("⚠️  SHAP não está disponível. Instale com: pip install shap")
            return None
        
        print("🔍 Analisando modelo com SHAP...")
        
        try:
            # Amostrar dados se muito grande
            if len(X) > sample_size:
                X_sample = X.sample(sample_size, random_state=42)
            else:
                X_sample = X
            
            # Criar explainer baseado no tipo de modelo
            if hasattr(model, 'predict_proba'):
                # Para modelos com probabilidades
                explainer = shap.Explainer(model, X_sample)
                shap_values = explainer(X_sample)
                
                # Plot de importância
                fig_summary = plt.figure(figsize=(12, 8))
                shap.summary_plot(shap_values, X_sample, show=False)
                plt.tight_layout()
                self.plots[f'shap_summary_{model_name}'] = fig_summary
                
                # Plot de dependência para cada feature importante
                shap_importance = pd.DataFrame({
                    'feature': X_sample.columns,
                    'shap_importance': np.abs(shap_values.values).mean(0)
                }).sort_values('shap_importance', ascending=False)
                
                top_features = shap_importance.head(5)['feature'].tolist()
                
                for feature in top_features:
                    fig_dep = plt.figure(figsize=(10, 6))
                    shap.dependence_plot(feature, shap_values.values, X_sample, show=False)
                    plt.tight_layout()
                    self.plots[f'shap_dependence_{feature}_{model_name}'] = fig_dep
                
                shap_results = {
                    'shap_values': shap_values.values.tolist() if hasattr(shap_values.values, 'tolist') else shap_values.values,
                    'shap_importance': shap_importance.to_dict(),
                    'available_plots': list(self.plots.keys())
                }
                
                print("✅ Análise SHAP concluída")
                return shap_results
                
        except Exception as e:
            print(f"❌ Erro na análise SHAP: {str(e)}")
            return None
    
    def generate_report(self, model_name: str, output_dir: str = "results/reports") -> str:
        """Gera relatório completo de avaliação"""
        import json
        import os
        
        os.makedirs(output_dir, exist_ok=True)
        
        if model_name not in self.results:
            raise ValueError(f"Modelo '{model_name}' não encontrado nos resultados")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(output_dir, f"report_{model_name}_{timestamp}.json")
        
        # Coletar todos os dados do modelo
        report_data = {
            'model_name': model_name,
            'evaluation_date': timestamp,
            'metrics': self.results[model_name]['metrics'],
            'problem_type': self.results[model_name]['problem_type'],
            'plots_generated': list(self.plots.keys()),
            'feature_importance': self.results[model_name].get('feature_importance', {}),
            'evaluation_summary': self._generate_summary(self.results[model_name]['metrics'])
        }
        
        # Salvar relatório
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        # Salvar plots
        plots_dir = os.path.join(output_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        
        for plot_name, fig in self.plots.items():
            if plot_name.startswith(model_name) or model_name in plot_name:
                plot_file = os.path.join(plots_dir, f"{plot_name}_{timestamp}.png")
                fig.savefig(plot_file, dpi=300, bbox_inches='tight')
        
        print(f"📋 Relatório gerado: {report_file}")
        
        return report_file
    
    def _generate_summary(self, metrics: Dict) -> Dict:
        """Gera um resumo das métricas"""
        summary = {}
        
        if 'accuracy' in metrics:  # Classificação
            summary['model_type'] = 'classification'
            summary['primary_metrics'] = {
                'accuracy': metrics['accuracy'],
                'f1_score': metrics.get('f1', None),
                'roc_auc': metrics.get('roc_auc', None)
            }
            
            # Avaliação qualitativa
            accuracy = metrics['accuracy']
            if accuracy >= 0.9:
                summary['performance_rating'] = 'Excellent'
            elif accuracy >= 0.8:
                summary['performance_rating'] = 'Good'
            elif accuracy >= 0.7:
                summary['performance_rating'] = 'Fair'
            else:
                summary['performance_rating'] = 'Poor'
        
        else:  # Regressão
            summary['model_type'] = 'regression'
            summary['primary_metrics'] = {
                'rmse': metrics.get('rmse', None),
                'mae': metrics.get('mae', None),
                'r2': metrics.get('r2', None)
            }
            
            # Avaliação qualitativa baseada no R²
            r2 = metrics.get('r2', 0)
            if r2 >= 0.8:
                summary['performance_rating'] = 'Excellent'
            elif r2 >= 0.6:
                summary['performance_rating'] = 'Good'
            elif r2 >= 0.4:
                summary['performance_rating'] = 'Fair'
            else:
                summary['performance_rating'] = 'Poor'
        
        # Overfitting analysis
        if 'overfitting_analysis' in metrics:
            summary['overfitting'] = metrics['overfitting_analysis']
        
        return summary
    
    def compare_all_models(self, models_results: Dict) -> pd.DataFrame:
        """Compara todos os modelos treinados"""
        comparison_data = []
        
        for model_name, results in models_results.items():
            metrics = results['metrics']
            problem_type = results['problem_type']
            
            row = {'model': model_name}
            
            if problem_type == 'classification':
                row.update({
                    'accuracy': metrics.get('accuracy', np.nan),
                    'precision': metrics.get('precision', np.nan),
                    'recall': metrics.get('recall', np.nan),
                    'f1': metrics.get('f1', np.nan),
                    'roc_auc': metrics.get('roc_auc', np.nan)
                })
            else:
                row.update({
                    'rmse': metrics.get('rmse', np.nan),
                    'mae': metrics.get('mae', np.nan),
                    'r2': metrics.get('r2', np.nan),
                    'mape': metrics.get('mape', np.nan)
                })
            
            # Adicionar análise de overfitting se disponível
            if 'overfitting_analysis' in metrics:
                overfit = metrics['overfitting_analysis']
                row['has_overfitting'] = overfit.get('has_overfitting', False)
                row['overfitting_score'] = overfit.get('accuracy_difference', 
                                                      overfit.get('r2_difference', np.nan))
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Ordenar pela métrica apropriada
        if 'f1' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('f1', ascending=False)
        elif 'r2' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('r2', ascending=False)
        elif 'accuracy' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('accuracy', ascending=False)
        
        print("\n" + "="*60)
        print("🏆 COMPARAÇÃO DE TODOS OS MODELOS")
        print("="*60)
        print(comparison_df.to_string())
        
        # Salvar comparação
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_file = f"results/model_comparison_{timestamp}.csv"
        comparison_df.to_csv(comparison_file, index=False)
        print(f"\n💾 Comparação salva em: {comparison_file}")
        
        return comparison_df