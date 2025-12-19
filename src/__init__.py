"""
Módulo principal do projeto de análise de dados.
Contém funcionalidades para processar 8 arquivos Excel.
"""

__version__ = "1.0.0"
__author__ = "Seu Nome"
__email__ = "seu.email@exemplo.com"

from .data_loader import *
from .preprocess import *
from .features import *
from .models import *
from .train import *
from .utils import *
from .evaluate import *

# Lista de funções/módulos disponíveis
__all__ = [
    'DataLoader',
    'DataPreprocessor',
    'FeatureEngineer',
    'ModelTrainer',
    'ModelEvaluator',
    'plot_utils',
    'config_loader'
]