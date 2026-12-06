# Newsletter multi-esporte — plano de MVP

## Posicionamento
"Probabilidades calibradas + explicação em português" para F1, futebol e NBA. O diferencial não é acertar palpites, e sim **publicar a calibração**: toda edição mostra previsto vs. real e o Brier acumulado. Sem recomendação de aposta.

## Estratégia: um esporte por vez
Lançar só com **F1** (modelo já pronto). Adicionar futebol e NBA quando o formato e a rotina estiverem estáveis. Três esportes de uma vez dilui a qualidade e triplica o trabalho de dados.

## Estrutura de cada edição (F1, semanal por GP)
1. **Pós-qualificação:** tabela P(vitória / pódio / top 10 / DNF) + 3 parágrafos de análise (LLM rascunha, você revisa).
2. **Pós-corrida:** previsto vs. real, onde o modelo errou e por quê, Brier da corrida e acumulado da temporada.
3. **Um gráfico de calibração** por mês (transparência).

Futebol e NBA seguem a mesma estrutura: P(resultado) por simulação, destaque de padrões de time (formação, ritmo, lineups) e scoreboard de acerto.

## Pipeline mínimo
`dados do evento → simulação → probabilidades (JSON) → LLM rascunha → revisão humana → envio (Substack/Beehiiv) → após o evento: scoreboard automático`

- Automatizar com cron/GitHub Actions: baixar quali → simular → gerar rascunho.
- Guardar toda previsão **antes** do evento (timestamp) para o histórico ser auditável.

## Reaproveitar o TCC
- `src/training/evaluate.py`: métricas e protocolo "limiar na validação, teste uma vez" servem para o scoreboard.
- Monitoramento de deriva (PSI/KS): detectar quando o modelo degrada entre temporadas e disparar retreino.
- Faltam no TCC: calibração pós-hoc (isotônica/temperature scaling), amostragem Monte Carlo e camada LLM. Essas ficam no núcleo comum.

## Pré-requisitos
- Dados F1 2025/2026 e retreino.
- LICENSE e aviso "não afiliado à F1/FIA" (e equivalente para os outros esportes).
- Revisar termos das fontes de dados antes de cobrar (FastF1/F1, nba_api, StatsBomb).
- Limpar os repositórios (o TCC tem um caminho do Windows commitado como pasta de artefato do MLflow).

## Plano de 4 semanas
| Semana | Entrega |
|---|---|
| 1 | Nome, landing page, conta no Substack/Beehiiv; atualizar dados F1 |
| 2 | Pipeline automático quali→relatório; edição zero (retroativa, GP passado) |
| 3 | 1ª edição real + scoreboard pós-corrida |
| 4 | Ajustar formato; divulgar (Reddit/X/Instagram de F1 em PT-BR) |

## Métricas (após ~6 GPs)
Inscritos, abertura, respostas, conversão para pago. Go: ≥ 300 inscritos orgânicos ou ≥ 5% de conversão ou 2+ pedidos de parceria.

## Riscos
- Calendário F1 tem pausas; ter conteúdo de apoio (retrospectivas, explicações de método).
- Modelos de DNF e safety car são fracos; comunicar incerteza.
- Audiência PT-BR de analytics é nicho; validar antes de investir mais.
