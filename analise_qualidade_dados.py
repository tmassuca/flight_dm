"""
TECH CHALLENGE - ANÁLISE COM TRATAMENTO DE DADOS
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("ANÁLISE DE QUALIDADE E LIMPEZA DE DADOS".center(80))
print("=" * 80)

# ==============================================================================
# 1. CARREGAR DADOS
# ==============================================================================

print("\n📊 Carregando dados...")

import os
if os.path.exists('/mnt/user-data/uploads/flights_part.csv'):
    flights = pd.read_csv('/mnt/user-data/uploads/flights_part.csv')
    airlines = pd.read_csv('/mnt/user-data/uploads/airlines.csv')
    airports = pd.read_csv('/mnt/user-data/uploads/airports.csv')
    output_dir = '/mnt/user-data/outputs'
else:
    flights = pd.read_csv('./dados/flights.csv')
    airlines = pd.read_csv('./dados/airlines.csv')
    airports = pd.read_csv('./dados/airports.csv')
    output_dir = './outputs'

os.makedirs(output_dir, exist_ok=True)

print(f"✓ Voos: {len(flights):,} registros")
print(f"✓ Companhias: {len(airlines):,}")
print(f"✓ Aeroportos: {len(airports):,}")

# ==============================================================================
# 2. ANÁLISE DE QUALIDADE DOS DADOS
# ==============================================================================

print("\n" + "=" * 80)
print("ANÁLISE DE QUALIDADE DOS DADOS".center(80))
print("=" * 80)

# 2.1 Verificar códigos IATA válidos
print("\n" + "-" * 80)
print("VALIDAÇÃO DE CÓDIGOS IATA DE AEROPORTOS")
print("-" * 80)

# Códigos IATA válidos (devem ter exatamente 3 letras)
codigos_iata_validos = set(airports['IATA_CODE'].unique())

# Verificar ORIGIN_AIRPORT
origem_invalidos = flights[
    ~flights['ORIGIN_AIRPORT'].isin(codigos_iata_validos)
]['ORIGIN_AIRPORT'].value_counts()

print(f"\n📍 Códigos de ORIGEM:")
print(f"   Total únicos: {flights['ORIGIN_AIRPORT'].nunique()}")
print(f"   Válidos: {flights['ORIGIN_AIRPORT'].isin(codigos_iata_validos).sum():,}")
print(f"   Inválidos: {(~flights['ORIGIN_AIRPORT'].isin(codigos_iata_validos)).sum():,}")

if len(origem_invalidos) > 0:
    print(f"\n   ⚠️  Códigos inválidos encontrados:")
    for codigo, count in origem_invalidos.head(10).items():
        print(f"      {codigo}: {count} ocorrências")

# Verificar DESTINATION_AIRPORT
destino_invalidos = flights[
    ~flights['DESTINATION_AIRPORT'].isin(codigos_iata_validos)
]['DESTINATION_AIRPORT'].value_counts()

print(f"\n📍 Códigos de DESTINO:")
print(f"   Total únicos: {flights['DESTINATION_AIRPORT'].nunique()}")
print(f"   Válidos: {flights['DESTINATION_AIRPORT'].isin(codigos_iata_validos).sum():,}")
print(f"   Inválidos: {(~flights['DESTINATION_AIRPORT'].isin(codigos_iata_validos)).sum():,}")

if len(destino_invalidos) > 0:
    print(f"\n   ⚠️  Códigos inválidos encontrados:")
    for codigo, count in destino_invalidos.head(10).items():
        print(f"      {codigo}: {count} ocorrências")

# 2.2 Verificar códigos de companhias aéreas
print("\n" + "-" * 80)
print("VALIDAÇÃO DE CÓDIGOS DE COMPANHIAS AÉREAS")
print("-" * 80)

codigos_airlines_validos = set(airlines['IATA_CODE'].unique())

airline_invalidos = flights[
    ~flights['AIRLINE'].isin(codigos_airlines_validos)
]['AIRLINE'].value_counts()

print(f"\n✈️  Companhias aéreas:")
print(f"   Total únicos: {flights['AIRLINE'].nunique()}")
print(f"   Válidos: {flights['AIRLINE'].isin(codigos_airlines_validos).sum():,}")
print(f"   Inválidos: {(~flights['AIRLINE'].isin(codigos_airlines_validos)).sum():,}")

if len(airline_invalidos) > 0:
    print(f"\n   ⚠️  Códigos inválidos encontrados:")
    for codigo, count in airline_invalidos.head(10).items():
        print(f"      {codigo}: {count} ocorrências")

# 2.3 Verificar valores numéricos inválidos
print("\n" + "-" * 80)
print("VALIDAÇÃO DE VALORES NUMÉRICOS")
print("-" * 80)

# Distância não pode ser negativa ou zero
distancia_invalida = flights[(flights['DISTANCE'] <= 0) | (flights['DISTANCE'].isna())]
print(f"\n📏 Distância:")
print(f"   Valores inválidos (≤0 ou NaN): {len(distancia_invalida)}")

# Tempo programado não pode ser negativo
tempo_invalido = flights[(flights['SCHEDULED_TIME'] <= 0) | (flights['SCHEDULED_TIME'].isna())]
print(f"\n⏱️  Tempo programado:")
print(f"   Valores inválidos (≤0 ou NaN): {len(tempo_invalido)}")

# Atrasos muito extremos (outliers)
atraso_extremo = flights[flights['ARRIVAL_DELAY'].abs() > 500]
print(f"\n⏰ Atrasos extremos (>500 min):")
print(f"   Quantidade: {len(atraso_extremo)}")
if len(atraso_extremo) > 0:
    print(f"   Máximo: {flights['ARRIVAL_DELAY'].max():.0f} min")
    print(f"   Mínimo: {flights['ARRIVAL_DELAY'].min():.0f} min")

# ==============================================================================
# 3. LIMPEZA DE DADOS
# ==============================================================================

print("\n" + "=" * 80)
print("LIMPEZA E TRATAMENTO DE DADOS".center(80))
print("=" * 80)

# Criar cópia para limpeza
flights_clean = flights.copy()
registros_originais = len(flights_clean)

print(f"\n📊 Registros originais: {registros_originais:,}")

# 3.1 Remover registros com códigos IATA inválidos
print("\n🧹 Tratamento 1: Códigos IATA inválidos")

antes = len(flights_clean)
flights_clean = flights_clean[
    flights_clean['ORIGIN_AIRPORT'].isin(codigos_iata_validos) &
    flights_clean['DESTINATION_AIRPORT'].isin(codigos_iata_validos)
]
removidos = antes - len(flights_clean)
print(f"   Removidos: {removidos:,} registros ({removidos/antes*100:.2f}%)")

# 3.2 Remover registros com códigos de companhia inválidos
print("\n🧹 Tratamento 2: Códigos de companhias inválidos")

antes = len(flights_clean)
flights_clean = flights_clean[
    flights_clean['AIRLINE'].isin(codigos_airlines_validos)
]
removidos = antes - len(flights_clean)
print(f"   Removidos: {removidos:,} registros ({removidos/antes*100:.2f}%)")

# 3.3 Remover registros com valores numéricos inválidos
print("\n🧹 Tratamento 3: Valores numéricos inválidos")

antes = len(flights_clean)
flights_clean = flights_clean[
    (flights_clean['DISTANCE'] > 0) &
    (flights_clean['SCHEDULED_TIME'] > 0) &
    (flights_clean['DISTANCE'].notna()) &
    (flights_clean['SCHEDULED_TIME'].notna())
]
removidos = antes - len(flights_clean)
print(f"   Removidos: {removidos:,} registros ({removidos/antes*100:.2f}%)")

# 3.4 Tratar outliers extremos (opcional - só log)
print("\n🧹 Tratamento 4: Outliers extremos (análise)")

outliers_atraso = flights_clean[flights_clean['ARRIVAL_DELAY'].abs() > 500]
print(f"   Atrasos >500 min: {len(outliers_atraso)} ({len(outliers_atraso)/len(flights_clean)*100:.2f}%)")
print(f"   ℹ️  Mantidos para análise (podem ser casos reais)")

# 3.5 Corrigir tipos de dados
print("\n🧹 Tratamento 5: Otimização de tipos de dados")

# Converter para tipos mais eficientes
flights_clean['YEAR'] = flights_clean['YEAR'].astype('int16')
flights_clean['MONTH'] = flights_clean['MONTH'].astype('int8')
flights_clean['DAY'] = flights_clean['DAY'].astype('int8')
flights_clean['DAY_OF_WEEK'] = flights_clean['DAY_OF_WEEK'].astype('int8')
flights_clean['CANCELLED'] = flights_clean['CANCELLED'].astype('int8')

memoria_antes = flights.memory_usage(deep=True).sum() / 1024 / 1024
memoria_depois = flights_clean.memory_usage(deep=True).sum() / 1024 / 1024
economia = (1 - memoria_depois/memoria_antes) * 100

print(f"   Memória antes: {memoria_antes:.2f} MB")
print(f"   Memória depois: {memoria_depois:.2f} MB")
print(f"   Economia: {economia:.1f}%")

# ==============================================================================
# 4. RESUMO FINAL
# ==============================================================================

print("\n" + "=" * 80)
print("RESUMO DA LIMPEZA DE DADOS".center(80))
print("=" * 80)

registros_finais = len(flights_clean)
removidos_total = registros_originais - registros_finais

print(f"\n📊 Estatísticas:")
print(f"   Registros originais: {registros_originais:,}")
print(f"   Registros limpos: {registros_finais:,}")
print(f"   Removidos: {removidos_total:,} ({removidos_total/registros_originais*100:.2f}%)")
print(f"   Taxa de retenção: {registros_finais/registros_originais*100:.1f}%")

print(f"\n✅ Qualidade dos dados:")
print(f"   Códigos IATA válidos: 100%")
print(f"   Códigos companhias válidos: 100%")
print(f"   Valores numéricos válidos: 100%")

# ==============================================================================
# 5. SALVAR DADOS LIMPOS
# ==============================================================================

print("\n" + "=" * 80)
print("SALVANDO DADOS LIMPOS".center(80))
print("=" * 80)

# Salvar CSV limpo
output_csv = os.path.join(output_dir, 'flights_clean.csv')
flights_clean.to_csv(output_csv, index=False)
print(f"\n✓ Dados limpos salvos: {output_csv}")
print(f"  Tamanho: {os.path.getsize(output_csv) / 1024:.1f} KB")

# Salvar pickle para uso rápido
output_pkl = os.path.join(output_dir, 'flights_clean.pkl')
flights_clean.to_pickle(output_pkl)
print(f"\n✓ Dados limpos (pickle): {output_pkl}")
print(f"  Tamanho: {os.path.getsize(output_pkl) / 1024:.1f} KB")

# ==============================================================================
# 6. RELATÓRIO DE QUALIDADE
# ==============================================================================

print("\n" + "=" * 80)
print("RELATÓRIO DE QUALIDADE".center(80))
print("=" * 80)

relatorio = f"""
# RELATÓRIO DE QUALIDADE DE DADOS
## Tech Challenge - Fase 3

### Dados Originais
- **Total de registros:** {registros_originais:,}
- **Aeroportos únicos (origem):** {flights['ORIGIN_AIRPORT'].nunique()}
- **Aeroportos únicos (destino):** {flights['DESTINATION_AIRPORT'].nunique()}
- **Companhias aéreas:** {flights['AIRLINE'].nunique()}

### Problemas Identificados

1. **Códigos IATA Inválidos**
   - Aeroportos origem inválidos: {len(origem_invalidos)} códigos únicos
   - Aeroportos destino inválidos: {len(destino_invalidos)} códigos únicos
   - Registros afetados: {removidos_total:,}

2. **Códigos de Companhias Inválidos**
   - Códigos inválidos: {len(airline_invalidos)}

3. **Valores Numéricos Inválidos**
   - Distâncias inválidas: {len(distancia_invalida)}
   - Tempos inválidos: {len(tempo_invalido)}

4. **Outliers**
   - Atrasos extremos (>500 min): {len(atraso_extremo)}

### Ações Tomadas

1. ✅ Removidos registros com códigos IATA inválidos
2. ✅ Removidos registros com códigos de companhias inválidos
3. ✅ Removidos registros com valores numéricos inválidos
4. ✅ Otimizados tipos de dados (economia de {economia:.1f}%)
5. ✅ Outliers mantidos para análise (podem ser casos reais)

### Resultado Final

- **Registros limpos:** {registros_finais:,}
- **Taxa de retenção:** {registros_finais/registros_originais*100:.1f}%
- **Qualidade:** 100% dos registros têm dados válidos

### Recomendações para Modelagem

1. ✅ Dados prontos para uso em Machine Learning
2. ✅ Códigos categóricos validados
3. ✅ Valores numéricos consistentes
4. ⚠️  Considerar tratamento específico de outliers extremos
5. ⚠️  Avaliar impacto de valores ausentes em features de atraso

### Próximos Passos

Execute o script de treino usando os dados limpos:
```bash
python tech_challenge_flight_delays_lite.py
```

O script deve ser modificado para carregar `flights_clean.pkl` ao invés de `flights_part.csv`.
"""

# Salvar relatório
relatorio_path = os.path.join(output_dir, 'RELATORIO_QUALIDADE_DADOS.md')
with open(relatorio_path, 'w', encoding='utf-8') as f:
    f.write(relatorio)

print(f"\n✓ Relatório salvo: {relatorio_path}")

print("\n" + "=" * 80)
print("ANÁLISE DE QUALIDADE CONCLUÍDA!".center(80))
print("=" * 80)

print(f"""
📋 Arquivos gerados:
   1. {output_csv}
   2. {output_pkl}
   3. {relatorio_path}

💡 Próximo passo:
   Use flights_clean.pkl para treinar os modelos com dados de alta qualidade!
""")
