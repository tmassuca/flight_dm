"""
SISTEMA DE PREVISÃO DE ATRASOS DE VOOS - VERSÃO COMPATÍVEL
Interface de Linha de Comando
Tech Challenge - Fase 3
"""

import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime

# ==============================================================================
# BANNER
# ==============================================================================

print("=" * 80)
print(" " * 20 + "SISTEMA DE PREVISÃO DE ATRASOS DE VOOS")
print(" " * 25 + "Tech Challenge - Fase 3")
print("=" * 80)

# ==============================================================================
# CARREGAR MODELOS
# ==============================================================================

print("\n⏳ Carregando modelos de Machine Learning...")

# Procurar modelos
modelos_procurar = [
    './outputs/random_forest_balanced.pkl',
    './outputs/random_forest_classifier.pkl', 
    './outputs/random_forest_lite.pkl', 
    './outputs/random_forest_bigdata.pkl'
]

modelo = None
modelo_path = None

for arquivo in modelos_procurar:
    if os.path.exists(arquivo):
        try:
            modelo = joblib.load(arquivo)
            modelo_path = arquivo
            print(f"✅ Modelo carregado: {arquivo}")
            break
        except Exception as e:
            print(f"⚠️  Erro: {e}")

if modelo is None:
    print("❌ ERRO: Nenhum modelo encontrado!")
    print("\n💡 Execute primeiro: python tech_challenge_balanced.py")
    exit()

# Carregar scaler
scalers_procurar = ['scaler_balanced.pkl', 'scaler.pkl', 'scaler_lite.pkl', 'scaler_bigdata.pkl']
scaler = None

for arquivo in scalers_procurar:
    if os.path.exists(arquivo):
        try:
            scaler = joblib.load(arquivo)
            print(f"✅ Scaler carregado: {arquivo}")
            break
        except:
            pass

if scaler is None:
    print("⚠️  Scaler não encontrado")

print("\n✅ Sistema pronto!")

# ==============================================================================
# DETECTAR FEATURES DO MODELO
# ==============================================================================

print("\n" + "=" * 80)
print("CONFIGURAÇÃO DO MODELO".center(80))
print("=" * 80)

# Tentar obter features do modelo
FEATURES_MODELO = None

try:
    FEATURES_MODELO = list(modelo.feature_names_in_)
    print(f"\n✅ Modelo usa {len(FEATURES_MODELO)} features:")
    for i, f in enumerate(FEATURES_MODELO, 1):
        print(f"   {i:2d}. {f}")
except:
    print("\n⚠️  feature_names_in_ não disponível")
    print("   Usando configuração padrão...")
    
    # Definir features manualmente (ordem do treino)
    FEATURES_MODELO = [
        'MONTH',
        'DAY',
        'DAY_OF_WEEK',
        'SCHEDULED_DEP_HOUR',
        'SCHEDULED_TIME',
        'DISTANCE',
        'IS_WEEKEND',
        'ORIGIN_FREQ',
        'DEST_FREQ',
        'AIRLINE_FREQ',
        'AIRLINE_ENCODED',
        'ORIGIN_AIRPORT_ENCODED',
        'DESTINATION_AIRPORT_ENCODED'
    ]
    
    # Verificar número esperado
    try:
        n_features = modelo.n_features_in_
        if len(FEATURES_MODELO) != n_features:
            print(f"   ⚠️  Ajustando para {n_features} features...")
            if len(FEATURES_MODELO) < n_features:
                for i in range(len(FEATURES_MODELO), n_features):
                    FEATURES_MODELO.append(f'FEATURE_{i}')
            else:
                FEATURES_MODELO = FEATURES_MODELO[:n_features]
    except:
        pass
    
    print(f"   ✅ Configuradas {len(FEATURES_MODELO)} features")

# ==============================================================================
# DICIONÁRIOS
# ==============================================================================

meses = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro"
}

dias_semana = {
    1: "Segunda-feira", 2: "Terça-feira", 3: "Quarta-feira",
    4: "Quinta-feira", 5: "Sexta-feira", 6: "Sábado", 7: "Domingo"
}

# ==============================================================================
# FUNÇÃO DE PREVISÃO
# ==============================================================================

def fazer_previsao(dados_input):
    """
    Faz previsão baseado nos dados de entrada
    Retorna: (predicao, prob_no_horario, prob_atrasado)
    """
    # Criar DataFrame com features na ordem correta
    valores = []
    
    for feature in FEATURES_MODELO:
        if feature in dados_input:
            valores.append(dados_input[feature])
        else:
            # Valor padrão se feature não fornecida
            if 'FREQ' in feature or 'COUNT' in feature:
                valores.append(50)
            elif 'ENCODED' in feature:
                valores.append(0)
            elif 'WEEKEND' in feature:
                valores.append(0)
            else:
                valores.append(0)
    
    # Criar array numpy
    X = np.array([valores])
    
    # Normalizar se tiver scaler
    if scaler is not None:
        X = scaler.transform(X)
    
    # Fazer previsão
    predicao = modelo.predict(X)[0]
    probabilidades = modelo.predict_proba(X)[0]
    
    return predicao, probabilidades[0], probabilidades[1]

# ==============================================================================
# LOOP PRINCIPAL
# ==============================================================================

historico_predicoes = []

while True:
    print("\n" + "=" * 80)
    print("NOVA PREVISÃO".center(80))
    print("=" * 80)
    
    try:
        # Coletar dados
        print("\n📋 Dados do Voo:")
        print("-" * 80)
        
        mes = int(input("Mês (1-12): "))
        dia = int(input("Dia (1-31): "))
        dia_semana = int(input("Dia da semana (1=Seg, 7=Dom): "))
        hora_partida = int(input("Hora de partida (0-23): "))
        tempo_voo = int(input("Tempo de voo (minutos): "))
        distancia = int(input("Distância (milhas): "))
        
        # Validações básicas
        if not (1 <= mes <= 12):
            print("❌ Mês inválido!")
            continue
        if not (1 <= dia <= 31):
            print("❌ Dia inválido!")
            continue
        if not (1 <= dia_semana <= 7):
            print("❌ Dia da semana inválido!")
            continue
        if not (0 <= hora_partida <= 23):
            print("❌ Hora inválida!")
            continue
        
        # Calcular features derivadas
        is_weekend = 1 if dia_semana in [6, 7] else 0
        
        # Preparar dados
        dados_voo = {
            'MONTH': mes,
            'DAY': dia,
            'DAY_OF_WEEK': dia_semana,
            'SCHEDULED_DEP_HOUR': hora_partida,
            'SCHEDULED_TIME': tempo_voo,
            'DISTANCE': distancia,
            'IS_WEEKEND': is_weekend,
            'ORIGIN_FREQ': 100,  # Valor padrão
            'DEST_FREQ': 100,    # Valor padrão
            'AIRLINE_FREQ': 100, # Valor padrão
            'AIRLINE_ENCODED': 0,
            'ORIGIN_AIRPORT_ENCODED': 0,
            'DESTINATION_AIRPORT_ENCODED': 0
        }
        
        # Fazer previsão
        print("\n⏳ Processando...")
        
        predicao, prob_no_horario, prob_atrasado = fazer_previsao(dados_voo)
        
        # Exibir resultado
        print("\n" + "=" * 80)
        print("📊 RESULTADO DA PREVISÃO".center(80))
        print("=" * 80)
        
        print(f"\n📅 Data: {dia} de {meses[mes]} ({dias_semana[dia_semana]})")
        print(f"🕐 Horário: {hora_partida:02d}:00")
        print(f"📏 Distância: {distancia} milhas")
        print(f"⏱️  Tempo: {tempo_voo} min")
        
        print("\n" + "-" * 80)
        
        if predicao == 1:
            print("\n⚠️  PREVISÃO: VOO PROVAVELMENTE VAI ATRASAR")
            print(f"\n   Probabilidade de ATRASO: {prob_atrasado*100:.1f}%")
            print(f"   Probabilidade de pontualidade: {prob_no_horario*100:.1f}%")
            
            # Barra visual
            barra = int(prob_atrasado * 50)
            print(f"\n   Atraso:   [{'█' * barra}{'░' * (50-barra)}] {prob_atrasado*100:.1f}%")
            
        else:
            print("\n✅ PREVISÃO: VOO PROVAVELMENTE SERÁ PONTUAL")
            print(f"\n   Probabilidade de PONTUALIDADE: {prob_no_horario*100:.1f}%")
            print(f"   Probabilidade de atraso: {prob_atrasado*100:.1f}%")
            
            # Barra visual
            barra = int(prob_no_horario * 50)
            print(f"\n   Pontual:  [{'█' * barra}{'░' * (50-barra)}] {prob_no_horario*100:.1f}%")
        
        # Análise de fatores
        print("\n" + "-" * 80)
        print("🔍 ANÁLISE DE FATORES DE RISCO:")
        print("-" * 80)
        
        fatores_risco = []
        fatores_favoraveis = []
        
        # Distância
        if distancia > 1500:
            fatores_risco.append(f"Voo longo ({distancia} milhas)")
        elif distancia < 500:
            fatores_favoraveis.append(f"Voo curto ({distancia} milhas)")
        
        # Horário
        if 17 <= hora_partida <= 20:
            fatores_risco.append(f"Horário de pico ({hora_partida}h)")
        elif 5 <= hora_partida <= 8:
            fatores_favoraveis.append(f"Horário matinal ({hora_partida}h)")
        
        # Dia da semana
        if dia_semana in [4, 5]:  # Quinta/Sexta
            fatores_risco.append(f"{dias_semana[dia_semana]} (fim de semana)")
        elif dia_semana in [1, 2]:  # Segunda/Terça
            fatores_favoraveis.append(f"{dias_semana[dia_semana]} (início de semana)")
        
        # Tempo de voo
        if tempo_voo > 300:
            fatores_risco.append(f"Tempo longo ({tempo_voo} min)")
        
        if fatores_risco:
            print("\n⚠️  Fatores que AUMENTAM risco de atraso:")
            for i, fator in enumerate(fatores_risco, 1):
                print(f"   {i}. {fator}")
        
        if fatores_favoraveis:
            print("\n✅ Fatores que REDUZEM risco de atraso:")
            for i, fator in enumerate(fatores_favoraveis, 1):
                print(f"   {i}. {fator}")
        
        # Recomendações
        print("\n" + "-" * 80)
        print("💡 RECOMENDAÇÕES:")
        print("-" * 80)
        
        if prob_atrasado > 0.7:
            print("\n   ⚠️  ALTO RISCO DE ATRASO!")
            print("   → Chegue ao aeroporto com antecedência extra")
            print("   → Considere voos alternativos")
            print("   → Tenha plano B para conexões")
        elif prob_atrasado > 0.5:
            print("\n   ⚠️  RISCO MODERADO")
            print("   → Chegue com 15-30 min de antecedência extra")
            print("   → Monitore status do voo")
        else:
            print("\n   ✅ BAIXO RISCO")
            print("   → Chegue no horário padrão")
            print("   → Voo tem boa probabilidade de pontualidade")
        
        # Salvar no histórico
        historico_predicoes.append({
            'data': f"{dia}/{mes}",
            'dia_semana': dias_semana[dia_semana],
            'hora': f"{hora_partida:02d}:00",
            'distancia': distancia,
            'predicao': 'ATRASO' if predicao == 1 else 'PONTUAL',
            'prob_atraso': prob_atrasado
        })
        
        # Mostrar histórico
        if len(historico_predicoes) > 1:
            print("\n" + "=" * 80)
            print(f"📊 HISTÓRICO ({len(historico_predicoes)} previsões)".center(80))
            print("=" * 80)
            
            for i, prev in enumerate(historico_predicoes[-5:], 1):
                print(f"\n   {i}. {prev['data']} ({prev['dia_semana']}) - {prev['hora']}")
                print(f"      {prev['predicao']} - {prev['prob_atraso']*100:.1f}% de chance de atraso")
        
    except ValueError:
        print("\n❌ Entrada inválida! Use apenas números.")
        continue
    except KeyboardInterrupt:
        print("\n\n👋 Encerrando sistema...")
        break
    except Exception as e:
        print(f"\n❌ ERRO: {e}")
        import traceback
        traceback.print_exc()
        continue
    
    # Perguntar se quer fazer outra previsão
    print("\n" + "=" * 80)
    continuar = input("\n❓ Fazer outra previsão? (S/N): ").strip().upper()
    
    if continuar != 'S':
        print("\n" + "=" * 80)
        print("📊 RESUMO DA SESSÃO".center(80))
        print("=" * 80)
        
        if historico_predicoes:
            total = len(historico_predicoes)
            atrasos = sum(1 for p in historico_predicoes if p['predicao'] == 'ATRASO')
            pontuais = total - atrasos
            
            print(f"\n   Total de previsões: {total}")
            print(f"   Previsões de ATRASO: {atrasos} ({atrasos/total*100:.1f}%)")
            print(f"   Previsões PONTUAIS: {pontuais} ({pontuais/total*100:.1f}%)")
        
        print("\n👋 Obrigado por usar o sistema!")
        print("=" * 80)
        break

print("\n")
