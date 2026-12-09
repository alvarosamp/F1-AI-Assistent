# Edição Zero — F1: o que o modelo sabe e o que ainda não sabe

*Rascunho. Números extraídos do relatório `reports/drift_monitor_2026.md` do próprio repositório; nada abaixo é previsão de corrida. Revise antes de publicar.*

## Por que esta newsletter existe
Probabilidades calibradas, não palpites. Toda edição vai mostrar o que o modelo previu antes da corrida, o que aconteceu e o quanto ele errou. Sem recomendação de aposta.

## Como o modelo funciona (em 3 frases)
Ele simula a corrida 2.000 a 10.000 vezes, volta a volta, com modelos para tempo de volta, desgaste de pneu, safety car e abandono. Cada simulação sorteia os eventos incertos. A fração de simulações em que um piloto vence, sobe ao pódio ou abandona vira a probabilidade.

## Auditoria: como ele foi em 2026
O monitor de deriva do projeto comparou 198 previsões de 2026 com os resultados reais:

| Mercado | Brier atual | Brier de referência (2024) | Status |
|---|---|---|---|
| Vitória | 0,020 | 0,035 | CRÍTICO |
| Pódio | 0,072 | 0,081 | OK |
| Top 6 | 0,113 | 0,077 | CRÍTICO |
| Top 10 | 0,202 | 0,115 | CRÍTICO |
| Abandono (DNF) | 0,180 | 0,087 | CRÍTICO |

Leitura honesta:
- O modelo foi treinado com 2022–2024, e as regras de 2026 mudaram o carro. O próprio relatório diz que, com 2 ou mais mercados críticos, o modelo está **fora de regime** até o retreino com dados da temporada atual.
- O abandono é o pior caso: o modelo previu em média 8,8% e a taxa real foi 21,2%.
- O Brier de vitória parece melhor que o de referência, mas está marcado CRÍTICO por causa da calibração (ECE 0,016 contra 0,011). Antes de publicar, vale checar essa classificação com o rótulo do monitor.

## O que muda a partir da próxima edição
1. Retreino com dados de 2025 e 2026.
2. Previsões publicadas **antes** da corrida, com data e hora.
3. Scoreboard após cada GP: previsto contra real e Brier acumulado.

## Rodapé
Projeto independente, sem afiliação à Fórmula 1, à FIA ou às equipes. Não é aconselhamento de apostas.
