"""
Módulo com funções utilitárias para o projeto.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional, Union
import warnings
import yaml
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import logging
from tqdm import tqdm
import hashlib

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/project.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ProjectUtils:
    """Classe com utilitários gerais do projeto"""
    
    @staticmethod
    def setup_project(project_dir: str = ".") -> Dict:
        """Configura a estrutura de diretórios do projeto"""
        dirs = [
            'data/raw',
            'data/processed', 
            'data/external',
            'notebooks',
            'src',
            'models',
            'results/metrics',
            'results/plots',
            'results/predictions',
            'config',
            'logs',
            'reports'
        ]
        
        created_dirs = []
        for dir_path in dirs:
            full_path = os.path.join(project_dir, dir_path)
            os.makedirs(full_path, exist_ok=True)
            created_dirs.append(full_path)
        
        print("📁 Estrutura de diretórios criada:")
        for d in created_dirs:
            print(f"  ✓ {d}")
        
        return {'created_dirs': created_dirs}
    
    @staticmethod
    def load_config(config_name: str, config_dir: str = "config") -> Dict:
        """Carrega configurações de um arquivo YAML"""
        config_path = os.path.join(config_dir, f"{config_name}.yaml")
        
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Arquivo de configuração não encontrado: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        
        logger.info(f"Configuração carregada: {config_name}")
        return config
    
    @staticmethod
    def save_config(config: Dict, config_name: str, config_dir: str = "config") -> str:
        """Salva configurações em um arquivo YAML"""
        config_path = os.path.join(config_dir, f"{config_name}.yaml")
        
        with open(config_path, 'w', encoding='utf-8') as file:
            yaml.dump(config, file, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Configuração salva: {config_path}")
        return config_path
    
    @staticmethod
    def get_data_hash(df: pd.DataFrame) -> str:
        """Calcula hash MD5 dos dados para verificar integridade"""
        # Converter DataFrame para string e calcular hash
        data_str = df.to_string().encode('utf-8')
        return hashlib.md5(data_str).hexdigest()
    
    @staticmethod
    def check_memory_usage(df: pd.DataFrame) -> Dict:
        """Verifica uso de memória do DataFrame"""
        memory_usage = df.memory_usage(deep=True).sum() / 1024**2  # MB
        memory_by_dtype = {}
        
        for dtype in df.dtypes.unique():
            cols = df.select_dtypes(include=[dtype]).columns
            mem = df[cols].memory_usage(deep=True).sum() / 1024**2
            memory_by_dtype[str(dtype)] = {
                'columns': len(cols),
                'memory_mb': mem,
                'percentage': mem / memory_usage * 100
            }
        
        return {
            'total_memory_mb': memory_usage,
            'memory_by_dtype': memory_by_dtype,
            'suggestions': ProjectUtils._suggest_memory_optimizations(df)
        }
    
    @staticmethod
    def _suggest_memory_optimizations(df: pd.DataFrame) -> List[str]:
        """Sugere otimizações de memória para o DataFrame"""
        suggestions = []
        
        # Verificar tipos numéricos
        for col in df.select_dtypes(include=['int64', 'float64']).columns:
            col_min = df[col].min()
            col_max = df[col].max()
            
            # Sugerir downcasting para ints
            if df[col].dtype == 'int64':
                if col_min >= 0 and col_max <= 255:
                    suggestions.append(f"Coluna '{col}' pode ser downcast para uint8")
                elif col_min >= -128 and col_max <= 127:
                    suggestions.append(f"Coluna '{col}' pode ser downcast para int8")
                elif col_min >= 0 and col_max <= 65535:
                    suggestions.append(f"Coluna '{col}' pode ser downcast para uint16")
        
        # Verificar categóricas
        for col in df.select_dtypes(include=['object']).columns:
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:
                suggestions.append(f"Coluna '{col}' pode ser convertida para category")
        
        return suggestions
    
    @staticmethod
    def optimize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Otimiza o DataFrame para reduzir uso de memória"""
        df_optimized = df.copy()
        
        # Otimizar inteiros
        int_cols = df_optimized.select_dtypes(include=['int']).columns
        for col in int_cols:
            col_min = df_optimized[col].min()
            col_max = df_optimized[col].max()
            
            if col_min >= 0:
                if col_max <= 255:
                    df_optimized[col] = df_optimized[col].astype('uint8')
                elif col_max <= 65535:
                    df_optimized[col] = df_optimized[col].astype('uint16')
                elif col_max <= 4294967295:
                    df_optimized[col] = df_optimized[col].astype('uint32')
            else:
                if col_min >= -128 and col_max <= 127:
                    df_optimized[col] = df_optimized[col].astype('int8')
                elif col_min >= -32768 and col_max <= 32767:
                    df_optimized[col] = df_optimized[col].astype('int16')
                elif col_min >= -2147483648 and col_max <= 2147483647:
                    df_optimized[col] = df_optimized[col].astype('int32')
        
        # Otimizar floats
        float_cols = df_optimized.select_dtypes(include=['float']).columns
        for col in float_cols:
            df_optimized[col] = df_optimized[col].astype('float32')
        
        # Converter objetos para categóricas quando apropriado
        obj_cols = df_optimized.select_dtypes(include=['object']).columns
        for col in obj_cols:
            num_unique = df_optimized[col].nunique()
            num_total = len(df_optimized[col])
            
            if num_unique / num_total < 0.5:  # Se menos de 50% únicos
                df_optimized[col] = df_optimized[col].astype('category')
        
        # Calcular economia
        orig_memory = df.memory_usage(deep=True).sum() / 1024**2
        opt_memory = df_optimized.memory_usage(deep=True).sum() / 1024**2
        savings = orig_memory - opt_memory
        savings_pct = savings / orig_memory * 100
        
        logger.info(f"Memória otimizada: {orig_memory:.2f}MB → {opt_memory:.2f}MB "
                   f"({savings:.2f}MB economizados, {savings_pct:.1f}%)")
        
        return df_optimized

class PlotUtils:
    """Classe utilitária para visualizações"""
    
    @staticmethod
    def setup_plot_style(style: str = 'seaborn-v0_8-darkgrid',
                        palette: str = 'viridis',
                        context: str = 'notebook'):
        """Configura o estilo dos plots"""
        plt.style.use(style)
        sns.set_palette(palette)
        sns.set_context(context)
        
        # Configurar fontes
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 16
        plt.rcParams['axes.labelsize'] = 14
        plt.rcParams['xtick.labelsize'] = 12
        plt.rcParams['ytick.labelsize'] = 12
        plt.rcParams['legend.fontsize'] = 12
        plt.rcParams['figure.titlesize'] = 18
    
    @staticmethod
    def save_figure(fig, filename: str, output_dir: str = "results/plots",
                   formats: List[str] = ['png', 'pdf'], dpi: int = 300):
        """Salva figura em múltiplos formatos"""
        os.makedirs(output_dir, exist_ok=True)
        
        for fmt in formats:
            filepath = os.path.join(output_dir, f"{filename}.{fmt}")
            fig.savefig(filepath, format=fmt, dpi=dpi, bbox_inches='tight')
            logger.info(f"Figura salva: {filepath}")
    
    @staticmethod
    def plot_feature_importance(feature_importance: Dict, top_n: int = 20,
                              title: str = "Feature Importance") -> plt.Figure:
        """Plota importância das features"""
        # Ordenar features por importância
        sorted_features = sorted(feature_importance.items(), 
                                key=lambda x: x[1], 
                                reverse=True)[:top_n]
        
        features, importance = zip(*sorted_features)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        y_pos = np.arange(len(features))
        
        ax.barh(y_pos, importance, align='center')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.invert_yaxis()  # Maior importância no topo
        ax.set_xlabel('Importance')
        ax.set_title(title)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_correlation_matrix(df: pd.DataFrame, method: str = 'pearson',
                              title: str = "Correlation Matrix") -> plt.Figure:
        """Plota matriz de correlação"""
        # Calcular correlação apenas para colunas numéricas
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.shape[1] < 2:
            logger.warning("Menos de 2 colunas numéricas para matriz de correlação")
            return None
        
        corr_matrix = numeric_df.corr(method=method)
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Mascarar a diagonal
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Plotar heatmap
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True,
                   linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
        
        ax.set_title(title, fontsize=16)
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_learning_curve(train_sizes: np.array, train_scores: np.array,
                           val_scores: np.array, title: str = "Learning Curve") -> plt.Figure:
        """Plota curva de aprendizado"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                       alpha=0.1, color='blue')
        
        ax.plot(train_sizes, val_mean, 'o-', color='green', label='Validation score')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                       alpha=0.1, color='green')
        
        ax.set_xlabel('Training examples')
        ax.set_ylabel('Score')
        ax.set_title(title)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

class FileUtils:
    """Classe utilitária para operações com arquivos"""
    
    @staticmethod
    def find_files(directory: str, pattern: str = "*", 
                  recursive: bool = True) -> List[str]:
        """Encontra arquivos que correspondem a um padrão"""
        from glob import glob
        
        if recursive:
            pattern = os.path.join(directory, "**", pattern)
        else:
            pattern = os.path.join(directory, pattern)
        
        files = glob(pattern, recursive=recursive)
        return files
    
    @staticmethod
    def get_file_info(filepath: str) -> Dict:
        """Obtém informações sobre um arquivo"""
        path = Path(filepath)
        
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        stats = path.stat()
        
        info = {
            'filename': path.name,
            'extension': path.suffix,
            'directory': str(path.parent),
            'size_bytes': stats.st_size,
            'size_mb': stats.st_size / 1024**2,
            'created': datetime.fromtimestamp(stats.st_ctime),
            'modified': datetime.fromtimestamp(stats.st_mtime),
            'accessed': datetime.fromtimestamp(stats.st_atime),
            'is_file': path.is_file(),
            'is_dir': path.is_dir(),
            'absolute_path': str(path.absolute())
        }
        
        return info
    
    @staticmethod
    def backup_file(filepath: str, backup_dir: str = "backups") -> str:
        """Cria um backup de um arquivo"""
        import shutil
        from datetime import datetime
        
        path = Path(filepath)
        
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")
        
        # Criar diretório de backup
        os.makedirs(backup_dir, exist_ok=True)
        
        # Nome do arquivo de backup
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{path.stem}_{timestamp}{path.suffix}"
        backup_path = os.path.join(backup_dir, backup_name)
        
        # Copiar arquivo
        shutil.copy2(filepath, backup_path)
        
        logger.info(f"Backup criado: {backup_path}")
        return backup_path

class ValidationUtils:
    """Classe utilitária para validações"""
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame, 
                          required_columns: List[str] = None,
                          required_dtypes: Dict = None,
                          min_rows: int = 1,
                          max_null_percentage: float = 0.5) -> Dict:
        """Valida um DataFrame"""
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Verificar se é um DataFrame
        if not isinstance(df, pd.DataFrame):
            validation_results['is_valid'] = False
            validation_results['errors'].append("O objeto não é um DataFrame")
            return validation_results
        
        # Verificar número de linhas
        if len(df) < min_rows:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Número de linhas ({len(df)}) menor que mínimo ({min_rows})"
            )
        
        # Verificar colunas obrigatórias
        if required_columns:
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                validation_results['is_valid'] = False
                validation_results['errors'].append(
                    f"Colunas obrigatórias ausentes: {missing_columns}"
                )
        
        # Verificar tipos de dados
        if required_dtypes:
            for col, expected_dtype in required_dtypes.items():
                if col in df.columns:
                    actual_dtype = str(df[col].dtype)
                    if actual_dtype != expected_dtype:
                        validation_results['warnings'].append(
                            f"Coluna '{col}': tipo esperado {expected_dtype}, "
                            f"tipo encontrado {actual_dtype}"
                        )
        
        # Verificar valores nulos
        null_percentage = df.isnull().sum().sum() / (len(df) * len(df.columns))
        if null_percentage > max_null_percentage:
            validation_results['warnings'].append(
                f"Porcentagem de valores nulos ({null_percentage:.1%}) "
                f"maior que o máximo permitido ({max_null_percentage:.1%})"
            )
        
        # Verificar duplicatas
        duplicate_rows = df.duplicated().sum()
        if duplicate_rows > 0:
            validation_results['warnings'].append(
                f"Encontradas {duplicate_rows} linhas duplicadas"
            )
        
        return validation_results
    
    @staticmethod
    def check_model_performance(y_true: pd.Series, y_pred: pd.Series, 
                               y_proba: np.array = None,
                               problem_type: str = 'classification') -> Dict:
        """Valida o desempenho de um modelo"""
        from sklearn.metrics import confusion_matrix, classification_report
        
        results = {}
        
        if problem_type == 'classification':
            # Matriz de confusão
            cm = confusion_matrix(y_true, y_pred)
            results['confusion_matrix'] = cm.tolist()
            
            # Relatório de classificação
            report = classification_report(y_true, y_pred, output_dict=True)
            results['classification_report'] = report
            
            # Métricas principais
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            results['accuracy'] = accuracy_score(y_true, y_pred)
            results['precision'] = precision_score(y_true, y_pred, average='weighted')
            results['recall'] = recall_score(y_true, y_pred, average='weighted')
            results['f1'] = f1_score(y_true, y_pred, average='weighted')
            
            # AUC-ROC se probabilidades disponíveis
            if y_proba is not None:
                from sklearn.metrics import roc_auc_score
                try:
                    results['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr')
                except:
                    results['roc_auc'] = None
        
        elif problem_type == 'regression':
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            
            results['mse'] = mean_squared_error(y_true, y_pred)
            results['rmse'] = np.sqrt(results['mse'])
            results['mae'] = mean_absolute_error(y_true, y_pred)
            results['r2'] = r2_score(y_true, y_pred)
        
        return results

# Funções de conveniência
def timer(func):
    """Decorator para medir tempo de execução"""
    import time
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time
        
        logger.info(f"Função '{func.__name__}' executada em {elapsed:.2f} segundos")
        
        return result
    
    return wrapper

def memory_usage(func):
    """Decorator para medir uso de memória"""
    import tracemalloc
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        tracemalloc.start()
        
        result = func(*args, **kwargs)
        
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        logger.info(f"Função '{func.__name__}' - "
                   f"Memória atual: {current / 1024**2:.2f}MB, "
                   f"Pico: {peak / 1024**2:.2f}MB")
        
        return result
    
    return wrapper