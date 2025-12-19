"""
Módulo para carregar e validar os 8 arquivos Excel.
"""
import pandas as pd
import numpy as np
import os
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import yaml
from datetime import datetime

class DataLoader:
    """Classe para carregamento e validação dos dados"""
    
    def __init__(self, config_path: str = "config/columns_config.yaml"):
        """Inicializa o carregador de dados com configurações"""
        self.config = self._load_config(config_path)
        self.data = None
        self.metadata = {}
        
    def _load_config(self, config_path: str) -> Dict:
        """Carrega configurações do arquivo YAML"""
        with open(config_path, 'r', encoding='utf-8') as file:
            return yaml.safe_load(file)
    
    def load_excel_files(self, folder_path: str, 
                        merge_method: str = 'concat') -> pd.DataFrame:
        """
        Carrega todos os arquivos Excel da pasta especificada
        
        Args:
            folder_path: Caminho para a pasta com os arquivos Excel
            merge_method: Método de combinação ('concat', 'merge')
            
        Returns:
            DataFrame combinado com todos os dados
        """
        print(f"Carregando arquivos Excel de: {folder_path}")
        
        dataframes = []
        file_info = []
        
        # Listar todos os arquivos Excel
        excel_files = [f for f in os.listdir(folder_path) 
                      if f.endswith(('.xlsx', '.xls'))]
        
        if len(excel_files) != 8:
            warnings.warn(f"Encontrados {len(excel_files)} arquivos. Esperados 8.")
        
        for i, filename in enumerate(sorted(excel_files)):
            file_path = os.path.join(folder_path, filename)
            print(f"  [{i+1}/{len(excel_files)}] Carregando {filename}")
            
            try:
                # Carregar arquivo Excel
                df = pd.read_excel(
                    file_path,
                    sheet_name=self.config['data']['excel_files']['sheet_name'],
                    na_values=self.config['data']['excel_files']['na_values']
                )
                
                # Adicionar metadados
                df['_source_file'] = filename
                df['_file_index'] = i + 1
                df['_load_timestamp'] = datetime.now()
                
                # Validar estrutura
                self._validate_dataframe(df, filename)
                
                dataframes.append(df)
                
                # Salvar informações do arquivo
                file_info.append({
                    'filename': filename,
                    'rows': len(df),
                    'columns': list(df.columns),
                    'missing_percentage': df.isnull().sum().sum() / (len(df) * len(df.columns))
                })
                
            except Exception as e:
                print(f"  Erro ao carregar {filename}: {str(e)}")
                continue
        
        # Combinar dataframes
        if merge_method == 'concat':
            combined_df = pd.concat(dataframes, ignore_index=True, sort=False)
        elif merge_method == 'merge':
            # Define uma coluna chave para merge (ajustar conforme necessidade)
            combined_df = dataframes[0]
            for df in dataframes[1:]:
                combined_df = pd.merge(combined_df, df, how='outer')
        else:
            raise ValueError("Método de merge deve ser 'concat' ou 'merge'")
        
        self.data = combined_df
        self.metadata['file_info'] = file_info
        self.metadata['total_rows'] = len(combined_df)
        self.metadata['total_columns'] = len(combined_df.columns)
        
        print(f"\n✅ Dados carregados com sucesso!")
        print(f"   Total de linhas: {self.metadata['total_rows']:,}")
        print(f"   Total de colunas: {self.metadata['total_columns']}")
        
        return combined_df
    
    def _validate_dataframe(self, df: pd.DataFrame, filename: str) -> None:
        """Valida a estrutura do DataFrame"""
        
        # Verificar colunas obrigatórias
        required_cols = self.config['required_columns']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            warnings.warn(f"Arquivo {filename} está sem colunas obrigatórias: {missing_cols}")
        
        # Verificar valores duplicados
        duplicate_rows = df.duplicated().sum()
        if duplicate_rows > 0:
            print(f"  ⚠️  {duplicate_rows} linhas duplicadas encontradas")
        
        # Verificar tipos de dados
        self._check_data_types(df, filename)
    
    def _check_data_types(self, df: pd.DataFrame, filename: str) -> None:
        """Verifica tipos de dados das colunas"""
        dtype_info = {}
        
        for col in df.columns:
            dtype_info[col] = str(df[col].dtype)
            
            # Verificar conversão para tipos esperados
            if col in self.config.get('dtype_mapping', {}):
                expected_type = self.config['dtype_mapping'][col]
                try:
                    if expected_type == 'datetime64':
                        pd.to_datetime(df[col])
                except:
                    warnings.warn(f"Coluna {col} no arquivo {filename} não pode ser convertida para {expected_type}")
        
        return dtype_info
    
    def get_data_summary(self) -> Dict:
        """Retorna um resumo dos dados carregados"""
        if self.data is None:
            return {}
        
        summary = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'missing_values': self.data.isnull().sum().to_dict(),
            'missing_percentage': (self.data.isnull().sum() / len(self.data) * 100).to_dict(),
            'numeric_summary': self.data.describe().to_dict() if self.data.select_dtypes(include=[np.number]).shape[1] > 0 else {},
            'categorical_summary': {},
            'memory_usage': self.data.memory_usage(deep=True).sum() / 1024**2,  # MB
            'file_info': self.metadata.get('file_info', [])
        }
        
        # Resumo de colunas categóricas
        cat_cols = self.data.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            summary['categorical_summary'][col] = {
                'unique_values': self.data[col].nunique(),
                'top_values': self.data[col].value_counts().head(5).to_dict()
            }
        
        return summary
    
    def save_processed_data(self, output_path: str) -> None:
        """Salva os dados processados"""
        if self.data is not None:
            # Salvar como CSV
            csv_path = os.path.join(output_path, 'dataset_completo.csv')
            self.data.to_csv(csv_path, index=False)
            print(f"Dados salvos em: {csv_path}")
            
            # Salvar metadados como JSON
            import json
            metadata_path = os.path.join(output_path, 'metadata.json')
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, indent=2, default=str)
            
            # Salvar resumo como CSV
            summary_df = pd.DataFrame({
                'coluna': self.data.columns,
                'tipo': self.data.dtypes.values,
                'valores_ausentes': self.data.isnull().sum().values,
                'percentual_ausentes': (self.data.isnull().sum() / len(self.data) * 100).values,
                'valores_unicos': [self.data[col].nunique() for col in self.data.columns]
            })
            summary_path = os.path.join(output_path, 'data_summary.csv')
            summary_df.to_csv(summary_path, index=False)