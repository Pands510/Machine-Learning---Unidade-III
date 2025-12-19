# config/__init__.py ou config/loader.py
import yaml
from pathlib import Path

class ConfigLoader:
    def __init__(self, config_dir="config/"):
        self.config_dir = Path(config_dir)
        
    def load_config(self, config_name):
        """Carrega um arquivo de configuração YAML"""
        config_path = self.config_dir / f"{config_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Arquivo {config_path} não encontrado")
        
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        
        return config
    
    def load_all_configs(self):
        """Carrega todas as configurações"""
        configs = {}
        config_files = [
            "paths",
            "params", 
            "model_params",
            "experiment_config",
            "columns_config",
            "preprocessing_pipeline"
        ]
        
        for config_file in config_files:
            try:
                configs[config_file] = self.load_config(config_file)
            except FileNotFoundError:
                print(f"Aviso: {config_file}.yaml não encontrado")
                
        return configs

# Exemplo de uso
if __name__ == "__main__":
    config_loader = ConfigLoader()
    configs = config_loader.load_all_configs()
    
    # Acessar configurações
    paths = configs["paths"]
    params = configs["params"]