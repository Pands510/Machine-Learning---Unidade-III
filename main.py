# main.py
import pandas as pd
from src.data_loader import load_excel_files
from src.preprocess import preprocess_data
from src.features import create_features
from src.train import train_model, evaluate_model

def main():
    # 1. Carregar dados
    print("Carregando 8 arquivos Excel...")
    raw_data = load_excel_files('data/raw')
    
    # 2. Pré-processamento
    print("Pré-processando dados...")
    processed_data = preprocess_data(raw_data)
    
    # 3. Engenharia de features
    print("Criando features...")
    features = create_features(processed_data)
    
    # 4. Treinar modelo
    print("Treinando modelos...")
    model = train_model(features)
    
    # 5. Avaliar
    print("Avaliando modelo...")
    results = evaluate_model(model, features)
    
    return results

if __name__ == "__main__":
    main()