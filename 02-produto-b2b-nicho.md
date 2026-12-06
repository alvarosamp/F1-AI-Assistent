# Ideia 2 — Produto B2B/nicho a partir do F1 AI Race Insights

## Tese
O motor (simulação Monte Carlo + calibração + briefing por LLM) gera **probabilidades calibradas por piloto**. Isso é matéria-prima para quem produz conteúdo ou joga fantasy, sem precisar tocar em apostas.

## Três caminhos (do menos ao mais arriscado)

### A. Newsletter / conteúdo "Probabilidades do GP" (RECOMENDADO para começar)
- **Cliente:** fãs de F1 que leem em português; depois, mídia/podcasts como licenciadores.
- **Entrega semanal:** pós-qualificação, tabela de P(vitória/pódio/top 10/DNF) + 3 parágrafos de análise gerados pelo LLM e revisados por você. Pós-corrida: "previsto vs. real" com Brier da semana (transparência = diferencial).
- **Por que primeiro:** custo ~zero, valida demanda, cria audiência e histórico público de acertos (prova de calibração).
- **Monetização:** gratuito + tier pago (histórico, API, alertas) via Substack/Beehiiv; depois patrocínio.
- **Métrica de validação (6–8 GPs):** inscritos, taxa de abertura, conversão para pago, respostas qualitativas.

### B. Ferramenta para Fantasy F1
- **Cliente:** jogadores de Fantasy (F1 Fantasy oficial) que montam equipes com orçamento.
- **Entrega:** otimizador de equipe — maximiza pontos esperados sob restrição de orçamento (programação linear/knapsack) usando as probabilidades. Precisa converter P(posição) em pontos esperados pela regra do Fantasy.
- **Diferencial:** pontos esperados + variância (perfil conservador vs. agressivo).
- **Risco:** depende de regras/pontuação do jogo oficial (verificar termos); não usa dados de apostas.

### C. API/ferramenta para mídia e analistas
- **Cliente:** podcasts, canais, redações pequenas.
- **Entrega:** dashboard/embeds de gráficos + endpoint de probabilidades. Venda B2B por assinatura.
- **Risco:** ciclo de venda lento; só vale após A provar tração.

## Pré-requisitos (bloqueiam qualquer caminho)
1. **Dados 2025/2026** e retreino — hoje só 2022–2024; previsões desatualizadas matam credibilidade.
2. **Licença e disclaimers:** LICENSE no repo, aviso "não afiliado à F1/FIA".
3. **Dados/Marca da F1:** FastF1 puxa do live timing da F1; revisar termos antes de monetizar. Para produto pago, publicar só probabilidades derivadas, nunca dados brutos. *(Não é parecer jurídico — validar com advogado antes de cobrar.)*
4. **Remover/isolar `betting_recommender.py`** do produto público (regulação de apostas).
5. **Demo online** + pipeline automatizado pós-qualy (cron: baixar quali → simular → gerar relatório).

## Roadmap sugerido (8 semanas)
| Semana | Entrega |
|---|---|
| 1 | Limpar repo, LICENSE, CI, fixar dependências, unificar LLM (Ollama *ou* HF) |
| 2 | Ingestão 2025/2026, retreino, nova calibração |
| 3 | Pipeline automático "quali → simulação → relatório" |
| 4 | Template da newsletter + landing page + demo online |
| 5–8 | Publicar a cada GP, medir métricas, decidir A→B ou A→C |

## Decisão de go/no-go (após ~6 GPs)
- Prosseguir se: ≥ 300 inscritos orgânicos **ou** ≥ 5% de conversão para pago **ou** 2+ pedidos de parceria.
- Caso contrário: manter como portfólio e focar na Ideia 3.

## Riscos
- Precisão limitada (DNF e safety car mal superam baselines) — comunicar incerteza, nunca prometer "palpites certos".
- Sazonalidade (calendário de ~24 GPs, pausa no inverno).
- Concorrência de conteúdo gratuito de análise; o diferencial é calibração publicada e transparência.
