# Ideia 3 — Reaproveitar o método em outros domínios

## O que é reaproveitável (o "núcleo" do projeto)
Abstraindo a F1, o projeto é:

1. **Modelo de dinâmica** (XGBoost: como um estado evolui passo a passo).
2. **Modelos de eventos raros** (DNF, safety car → falhas, choques externos).
3. **Simulação Monte Carlo** que propaga incerteza e gera distribuições, não só previsões pontuais.
4. **Calibração + validação walk-forward** (Brier, ECE) com anti-vazamento.
5. **LLM que explica o resultado** em linguagem de negócio.

Esse padrão = *"simule o futuro N vezes, entregue probabilidades calibradas e explique"*.

## Candidatos de domínio

| Domínio | Mapeamento | Valor | Dificuldade de dados | Nota |
|---|---|---|---|---|
| **Manutenção preditiva** | lap time → degradação do equipamento; DNF → falha; safety car → parada não planejada | Alto: custo de parada é alto | Média (precisa de sensores/histórico do cliente) | Pneu/desgaste ≈ vida útil restante (RUL) |
| **Risco de crédito / inadimplência** | estado do cliente por mês; DNF → default; Monte Carlo → perda esperada/stress test | Alto, mercado grande | Alta (dados sensíveis, LGPD, regulação BACEN) | Calibração é exatamente o que reguladores cobram |
| **Outros esportes** (futebol, MotoGP, ciclismo) | simulação de temporada/torneio com probabilidades | Médio | Baixa (dados abertos) | Mais fácil, mas mesmo problema de monetização da F1 |
| **Logística / previsão de atrasos** | tempo de rota; DNF → falha de entrega; Monte Carlo → SLA | Médio-alto | Média | Bom para PMEs |
| **Previsão de demanda com cenários** | demanda simulada + eventos raros | Médio | Média | Mercado concorrido |

## Recomendação
**Foco em manutenção preditiva (PME industrial/frota) como 1º alvo**, por:
- Analogia direta com o que você já construiu (degradação de pneu + falha + decisão de "pit").
- Dor clara e valor mensurável (reduzir parada não planejada).
- Menos regulação que crédito.

**Crédito** é o 2º candidato: maior mercado, mas exige conformidade (LGPD, validação de modelo) e acesso a dados — melhor via parceria ou estágio/emprego em fintech.

## Como validar sem cliente (barato)
1. Escolher **dataset público**: NASA C-MAPSS (turbofan RUL) ou datasets de manutenção de Kaggle.
2. Reimplementar o pipeline: features anti-leakage → modelo de degradação → simulação Monte Carlo de RUL → curva de calibração → briefing LLM ("recomendo parar a máquina X em 12 ciclos, P(falha)=18%").
3. Publicar como **case study** (post + repo + demo). Isso é portfólio e prova de conceito comercial ao mesmo tempo.
4. Usar o case para abordar 5–10 empresas locais (indústria, frotas, agro) e pedir uma conversa de 20 min.

## Refatoração necessária no repo
- Extrair um pacote **`simcore/`** independente de F1: interfaces `StateModel`, `EventModel`, `Simulator`, `Calibrator`, `Explainer`.
- F1 vira apenas um **adaptador** (`adapters/f1/`); novo domínio = novo adaptador.
- Manter testes de vazamento e de calibração como suíte genérica.

## Roadmap (6 semanas, paralelo ou após a Ideia 2)
| Semana | Entrega |
|---|---|
| 1 | Desenho do `simcore` e extração do núcleo |
| 2–3 | Adaptador C-MAPSS + modelo de RUL + calibração |
| 4 | Simulação Monte Carlo de RUL + briefing LLM |
| 5 | Case study público (README, notebook, demo) |
| 6 | Outreach a 10 contatos; coletar feedback |

## Critérios de sucesso
- Calibração (ECE < 0,05) no dataset público, com baseline reportado.
- Pelo menos 3 conversas com potenciais clientes.
- 1 piloto (mesmo gratuito) com dados reais em até 3 meses.

## Riscos
- Dados reais de empresas são difíceis de obter e frequentemente sujos.
- "Bom em F1" não prova valor industrial — o case com dado público e pelo menos um piloto real são o que convence.
- Escopo: não tentar vários domínios ao mesmo tempo; escolher um.
