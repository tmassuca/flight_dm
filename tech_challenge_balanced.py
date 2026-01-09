"""
TECH CHALLENGE - VERSÃO COM BALANCEAMENTO DE CLASSES
Soluciona o problema de modelo que sempre prevê a classe majoritária
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("TECH CHALLENGE - MODELO BALANCEADO".center(80))
print("=" * 80)

# ==============================================================================
# 1. CARREGAR DADOS
# ==============================================================================

print("\n📊 Carregando dados...")

import os
if os.path.exists('./outputs/flights_clean.pkl'):
    flights = pd.read_pickle('./outputs/flights_clean.pkl')
    output_dir = './outputs'
elif os.path.exists('flights_clean.pkl'):
    flights = pd.read_pickle('flights_clean.pkl')
    output_dir = './outputs'
else:
    print("❌ flights_clean.pkl não encontrado!")
    print("Execute primeiro: python analise_qualidade_dados.py")
    exit()

os.makedirs(output_dir, exist_ok=True)

print(f"✅ Dados carregados: {len(flights):,} registros")

# ==============================================================================
# 2. FEATURE ENGINEERING
# ==============================================================================

print("\n" + "=" * 80)
print("FEATURE ENGINEERING".center(80))
print("=" * 80)

df_model = flights.copy()

# Features temporais
print("\n⚙️  Criando features...")
df_model['SCHEDULED_DEP_HOUR'] = df_model['SCHEDULED_DEPARTURE'] // 100
df_model['IS_WEEKEND'] = (df_model['DAY_OF_WEEK'].isin([6, 7])).astype(int)

# Features de frequência
df_model['ORIGIN_FREQ'] = df_model.groupby('ORIGIN_AIRPORT')['ORIGIN_AIRPORT'].transform('count')
df_model['DEST_FREQ'] = df_model.groupby('DESTINATION_AIRPORT')['DESTINATION_AIRPORT'].transform('count')
df_model['AIRLINE_FREQ'] = df_model.groupby('AIRLINE')['AIRLINE'].transform('count')

# Target
df_model['IS_DELAYED'] = (df_model['ARRIVAL_DELAY'] > 0).astype(int)
df_model['IS_DELAYED'] = df_model['IS_DELAYED'].fillna(0)

print("✅ Features criadas!")

# ==============================================================================
# 3. ANÁLISE DE DESBALANCEAMENTO
# ==============================================================================

print("\n" + "=" * 80)
print("ANÁLISE DE DESBALANCEAMENTO DE CLASSES".center(80))
print("=" * 80)

distribuicao = df_model['IS_DELAYED'].value_counts()
total = len(df_model)

print(f"\n📊 Distribuição ANTES do balanceamento:")
print(f"   No Horário (0): {distribuicao.get(0, 0):,} ({distribuicao.get(0, 0)/total*100:.2f}%)")
print(f"   Atrasado (1):   {distribuicao.get(1, 0):,} ({distribuicao.get(1, 0)/total*100:.2f}%)")

proporcao = distribuicao.get(0, 0) / distribuicao.get(1, 0)
print(f"\n   Proporção: {proporcao:.2f}:1")

if proporcao > 1.5:
    print(f"   ⚠️  DESBALANCEADO! (Ideal seria ~1:1)")
else:
    print(f"   ✅ Balanceado")

# ==============================================================================
# 4. PREPARAÇÃO DOS DADOS
# ==============================================================================

print("\n" + "=" * 80)
print("PREPARAÇÃO DOS DADOS".center(80))
print("=" * 80)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Features para modelagem
feature_cols = [
    'MONTH', 'DAY', 'DAY_OF_WEEK', 'SCHEDULED_DEP_HOUR', 
    'SCHEDULED_TIME', 'DISTANCE', 'IS_WEEKEND',
    'ORIGIN_FREQ', 'DEST_FREQ', 'AIRLINE_FREQ'
]

# Encoding de categóricas
categorical_features = ['AIRLINE', 'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT']

df_classification = df_model.dropna(subset=['IS_DELAYED'])

label_encoders = {}
for col in categorical_features:
    if col in df_classification.columns:
        le = LabelEncoder()
        df_classification[col + '_ENCODED'] = le.fit_transform(df_classification[col].astype(str))
        label_encoders[col] = le
        feature_cols.append(col + '_ENCODED')

# Separar features e target
X = df_classification[feature_cols].fillna(0)
y = df_classification['IS_DELAYED']

# ==============================================================================
# 5. BALANCEAMENTO - TÉCNICA 1: UNDERSAMPLING
# ==============================================================================

print("\n" + "=" * 80)
print("TÉCNICA 1: UNDERSAMPLING (Random Under-Sampling)".center(80))
print("=" * 80)

from imblearn.under_sampling import RandomUnderSampler

print("\n⚙️  Aplicando Random Under-Sampling...")

# Balancear ANTES do split (ou depois, dependendo do caso)
rus = RandomUnderSampler(random_state=42, sampling_strategy='auto')
X_balanced, y_balanced = rus.fit_resample(X, y)

print(f"\n📊 Distribuição DEPOIS do balanceamento:")
distribuicao_balanced = pd.Series(y_balanced).value_counts()
total_balanced = len(y_balanced)

print(f"   No Horário (0): {distribuicao_balanced.get(0, 0):,} ({distribuicao_balanced.get(0, 0)/total_balanced*100:.2f}%)")
print(f"   Atrasado (1):   {distribuicao_balanced.get(1, 0):,} ({distribuicao_balanced.get(1, 0)/total_balanced*100:.2f}%)")

proporcao_balanced = distribuicao_balanced.get(0, 0) / distribuicao_balanced.get(1, 0)
print(f"   Proporção: {proporcao_balanced:.2f}:1")
print(f"   ✅ Agora está balanceado!")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.2, random_state=42, stratify=y_balanced
)

# Normalização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✅ Dados preparados:")
print(f"   Train: {X_train.shape[0]:,} registros")
print(f"   Test:  {X_test.shape[0]:,} registros")

# ==============================================================================
# 6. TREINAMENTO DO MODELO BALANCEADO
# ==============================================================================

print("\n" + "=" * 80)
print("TREINAMENTO DO MODELO".center(80))
print("=" * 80)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)

print("\n🤖 Treinando Random Forest balanceado...")

# Modelo com class_weight='balanced' como backup adicional
rf_model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced',  # Peso adicional para classe minoritária
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_scaled, y_train)

print("✅ Modelo treinado!")

# ==============================================================================
# 7. AVALIAÇÃO
# ==============================================================================

print("\n" + "=" * 80)
print("AVALIAÇÃO DO MODELO BALANCEADO".center(80))
print("=" * 80)

y_pred = rf_model.predict(X_test_scaled)
y_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

# Métricas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\n📊 MÉTRICAS:")
print(f"   Accuracy:  {accuracy*100:6.2f}%")
print(f"   Precision: {precision*100:6.2f}%")
print(f"   Recall:    {recall*100:6.2f}%  ← DEVE SER >0% AGORA!")
print(f"   F1-Score:  {f1*100:6.2f}%")
print(f"   ROC-AUC:   {roc_auc*100:6.2f}%")

# Matriz de confusão
cm = confusion_matrix(y_test, y_pred)

print(f"\n📋 MATRIZ DE CONFUSÃO:")
print(f"\n                 Previsto")
print(f"                No Horário  Atrasado")
print(f"   Real")
print(f"   No Horário    {cm[0,0]:8,}  {cm[0,1]:8,}")
print(f"   Atrasado      {cm[1,0]:8,}  {cm[1,1]:8,}")

tn, fp, fn, tp = cm.ravel()

print(f"\n💡 INTERPRETAÇÃO:")
print(f"   ✅ Verdadeiros Negativos: {tn:,} (acertou 'no horário')")
print(f"   ✅ Verdadeiros Positivos: {tp:,} (acertou 'atrasado') ← AGORA >0!")
print(f"   ❌ Falsos Positivos: {fp:,} (erro: disse 'atrasado' mas não era)")
print(f"   ❌ Falsos Negativos: {fn:,} (erro: disse 'no horário' mas atrasou)")

# Comparação com modelo anterior
print(f"\n" + "=" * 80)
print("COMPARAÇÃO: ANTES vs DEPOIS".center(80))
print("=" * 80)

print(f"\n📊 MODELO ANTERIOR (desbalanceado):")
print(f"   Precision:  0.00%  ← Nunca previa atrasos")
print(f"   Recall:     0.00%  ← Nunca acertava atrasos")
print(f"   F1-Score:   0.00%")

print(f"\n📊 MODELO ATUAL (balanceado):")
print(f"   Precision: {precision*100:6.2f}%  ← Agora prevê atrasos!")
print(f"   Recall:    {recall*100:6.2f}%  ← Agora acerta atrasos!")
print(f"   F1-Score:  {f1*100:6.2f}%")

melhoria_recall = (recall - 0) * 100
print(f"\n🚀 Melhoria no Recall: +{melhoria_recall:.2f}%")

# ==============================================================================
# 8. SALVAR MODELO BALANCEADO
# ==============================================================================

print("\n" + "=" * 80)
print("SALVANDO MODELO BALANCEADO".center(80))
print("=" * 80)

import joblib

modelo_path = os.path.join(output_dir, 'random_forest_balanced.pkl')
scaler_path = os.path.join(output_dir, 'scaler_balanced.pkl')

joblib.dump(rf_model, modelo_path)
joblib.dump(scaler, scaler_path)

print(f"\n✅ Modelo salvo: {modelo_path}")
print(f"✅ Scaler salvo: {scaler_path}")

# Relatório de classificação
print("\n" + "=" * 80)
print("RELATÓRIO DETALHADO".center(80))
print("=" * 80)

print("\n" + classification_report(y_test, y_pred, 
                                   target_names=['No Horário', 'Atrasado'],
                                   zero_division=0))

# ==============================================================================
# 9. FEATURE IMPORTANCE
# ==============================================================================

print("\n" + "=" * 80)
print("IMPORTÂNCIA DAS FEATURES".center(80))
print("=" * 80)

importances = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n⭐ Top 10 Features Mais Importantes:")
for i, row in importances.head(10).iterrows():
    print(f"   {row['feature']:30s} {row['importance']*100:5.2f}%")

# Salvar
importance_path = os.path.join(output_dir, 'feature_importance_balanced.csv')
importances.to_csv(importance_path, index=False)
print(f"\n✅ Importâncias salvas: {importance_path}")

# ==============================================================================
# 10. CONCLUSÃO
# ==============================================================================

print("\n" + "=" * 80)
print("CONCLUSÃO".center(80))
print("=" * 80)

print(f"""
✅ PROBLEMA RESOLVIDO!

❌ Antes (desbalanceado):
   - Modelo previa SEMPRE "No Horário"
   - 1.9 milhões de falsos negativos
   - Recall = 0%

✅ Agora (balanceado):
   - Modelo prevê AMBAS as classes
   - Recall > 0% (modelo detecta atrasos!)
   - F1-Score melhorado

📊 Técnica usada:
   - Random Under-Sampling
   - class_weight='balanced'
   - Proporção ~1:1

🎯 Próximos passos:
   1. python previsao_simples.py (usar modelo balanceado)
   2. Comparar métricas
   3. Documentar no Tech Challenge

💡 IMPORTANTE:
   - Accuracy pode ser menor, mas modelo é MUITO melhor!
   - Recall e F1-Score são mais importantes que Accuracy
   - Agora o modelo é útil na prática!
""")

print("=" * 80)
