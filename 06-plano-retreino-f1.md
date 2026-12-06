# Plano de retreino — F1 AI Race Insights

Objetivo: tirar o modelo do estado "fora de regime" (relatório de deriva 2026) e ter probabilidades que possam ser publicadas.
Baseado na leitura dos scripts do repositório. Itens marcados **[verificar]** eu não consegui confirmar sem rodar.

## Diagnóstico
- Modelo treinado só em 2022–2024; regras de 2026 (motores híbridos novos, aerodinâmica ativa) mudaram o carro.
- 4 de 5 mercados críticos no monitor de 2026; abandono previsto 8,8% contra 21,2% real.
- Os modelos treinados (`global_model_v3.pkl`, `dnf_model.pkl`, `sc_model.pkl`, `tyre_deg_model.pkl` etc.) **não estão no repositório**. Precisam ser regerados na sua máquina.
- O `dvc.yaml` está desatualizado (scripts antigos e caminhos absolutos do Windows). Use os comandos do README, não `dvc repro`.

## Etapa 0 — Preparar o ambiente (30 min)
```bash
git clone https://github.com/alvarosamp/F1-AI-Assistent && cd F1-AI-Assistent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
- Crie um branch `retrain-2026`.
- Dependências quase sem versão: depois de instalar, rode `pip freeze > requirements.lock` para registrar o que funcionou.

## Etapa 1 — Coletar dados (2–4 h por bloco, retomável)
1. Histórico 2022–2024: `python src/data/make_dataset_v2.py` (gera `data/raw/telemetry_full_v2.csv`).
2. **2025:** `make_dataset_v2.py` tem `YEARS = [2022, 2023, 2024]`. Acrescente 2025 à lista e rode de novo (é retomável). Isso preenche a lacuna entre o treino e 2026.
3. **2026:** `python src/data/make_dataset_2026.py` (gera `telemetry_full_2026.csv`, com colunas extras de telemetria).
4. Concatene 2026 em `telemetry_full_v2.csv`. O script de 2026 diz que o schema é compatível e as colunas novas ficam vazias no histórico.
- Dica: rode de madrugada; o FastF1 faz cache local, então reexecuções são rápidas.

## Etapa 2 — Features (1 min)
```bash
python src/features/build_features_v4.py
```
- Lê `telemetry_full_v2.csv`, grava `telemetry_features_race_v4.csv` e `..._quali_v4.csv`.
- **[verificar]** se o v4 trata `regulation_era = 3` (2026). O README fala em era 3 para a coleta de 2026; confira no código antes de treinar. O README manda rodar `build_features.py`, mas o pipeline atual usa o `build_features_v4.py`.

## Etapa 3 — Treinar (≈ 1 h)
```bash
python src/models/train_global_optuna.py      # tempo de volta, 25–40 min
python src/dnf/build_dnf_dataset.py
python src/dnf/train_dnf.py                   # abandono
python src/dnf/train_sc_model.py              # safety car
python src/dnf/tyre_model.py                  # pneus
```
Decisões de modelagem:
- **Regime como feature:** peso maior nas voltas de 2026 (poucas corridas, regime novo). Teste pesos 1×, 3× e 5×.
- **Abandono é o ponto fraco.** Com poucos abandonos em 2026, use priors de 2022–2025 e atualize aos poucos, em vez de treinar só em 2026.
- **Validação sem vazamento:** treine com dados até um corte e avalie só em corridas posteriores (walk-forward).

## Etapa 4 — Validar (o que decide se publicamos)
Dois testes, nesta ordem:
1. **Backtest de 2026 com corte:** treine em 2022–2025 + as primeiras N corridas de 2026; avalie nas corridas seguintes com `calibrate_season.py --season 2026`. Precisa de `data/processed/results_2026_real.csv` (gerado por `extract_season_results.py` **[verificar o formato]**).
2. **Monitor de deriva:** rode `src/analysis/drift_monitor.py` de novo e compare com o relatório atual.

Critério de aprovação (proposta, ajuste se quiser):
| Mercado | Aprovado se |
|---|---|
| Vitória, pódio | Brier melhor que o baseline "posição no grid" e ECE ≤ 0,03 |
| Top 6, top 10 | Brier melhor que o baseline e status ≠ CRÍTICO |
| Abandono | Média prevista dentro de ±3 p.p. da taxa real; senão, **não publicar** esse mercado |

Se um mercado reprovar, ele fica fora da newsletter até melhorar. Publicar só o que passou é coerente com a proposta de calibração.

## Etapa 5 — Congelar e publicar o processo
1. Guardar os modelos aprovados fora do Git comum (Git LFS, release do GitHub ou DVC remoto) com um número de versão (ex.: `v5-2026-12`).
2. Salvar o relatório de validação no repositório.
3. Corrigir o `dvc.yaml` para refletir os comandos reais, ou removê-lo.
4. Adicionar CI com `pytest` e LICENSE; remover do Git os logs, `teste.py` e o caminho do Windows no `.gitignore`/`dvc.yaml`.

## Etapa 6 — Rotina por GP
Pós-qualificação: `python src/predict_race_week.py --gp "<GP>" --grid <arquivo> --sims 2000` → salvar o JSON com data e hora **antes** da corrida → pós-corrida: scoreboard.

## Cronograma
| Dia | Entrega |
|---|---|
| 1 | Ambiente, branch, coleta 2022–2024 (em segundo plano) |
| 2 | Coleta 2025 e 2026; concatenação |
| 3 | Features v4 conferidas; treino dos 4 modelos |
| 4 | Backtest 2026 + drift monitor; decidir quais mercados passam |
| 5 | Congelar versão, relatório, limpeza do repositório |

## Riscos
- **Poucos dados de 2026** para um regime novo: o modelo pode melhorar pouco; aceite publicar só alguns mercados.
- **FastF1 / API da F1** pode falhar ou mudar; mantenha o cache e use a coleta retomável.
- **Tempo de máquina:** a coleta é a parte lenta; o treino é rápido.
- **Termos de uso dos dados da F1:** revisar antes de cobrar.
