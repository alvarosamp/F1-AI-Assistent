# Case: Manutenção preditiva (RUL com incerteza calibrada)

Reaproveita o padrão do projeto de F1: modelo de degradação → Monte Carlo → calibração → briefing.

## Status
- `src/rul.py`: pipeline completo (features só com passado, GroupKFold por motor, resíduos fora-da-amostra por faixa de predição, simulação Monte Carlo, cobertura de intervalos, Brier de P(falha ≤ 30 ciclos)).
- Testado **apenas em dados sintéticos** (`--synthetic`): RMSE ≈ 4,9; cobertura 80% ≈ 0,83; Brier 0,031 vs 0,179 do baseline. Isso valida o código, **não** o método: o sintético é fácil por construção.
- **C-MAPSS real ainda não foi baixado.** Próximo passo, depende do seu OK.

## Como rodar
```bash
python3 src/rul.py --synthetic
python3 src/rul.py --data data/CMAPSSData --subset FD001   # depois de baixar
```

## Dados reais
NASA C-MAPSS (FD001–FD004), arquivo `CMAPSSData.zip` no catálogo data.nasa.gov / data.gov; há espelhos no Hugging Face e IEEE DataPort. Conferir a licença na página oficial antes de redistribuir. Extrair em `data/CMAPSSData/`.

## Próximos passos
1. Baixar C-MAPSS e rodar em FD001; depois FD002–FD004 (múltiplas condições de operação — exigem normalização por regime).
2. Comparar com baselines (RUL constante, regressão linear) e reportar.
3. Trocar resíduos empíricos por conformal prediction e comparar a cobertura.
4. Adicionar camada de decisão: "parar a máquina?" por custo (parada planejada vs falha).
5. Briefing em linguagem natural (LLM) com P(falha) e incerteza.
6. Publicar notebook + demo.
