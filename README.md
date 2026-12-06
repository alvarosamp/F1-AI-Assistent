# F1 AI Race Insights — Produto e Expansão

Plano de avanço das ideias 2 e 3 levantadas na análise do repositório `alvarosamp/F1-AI-Assistent`.

## Arquivos
- [02-produto-b2b-nicho.md](02-produto-b2b-nicho.md) — newsletter, Fantasy F1, API para mídia
- [03-reuso-metodo-outros-dominios.md](03-reuso-metodo-outros-dominios.md) — manutenção preditiva, crédito, outros esportes

## Como as duas ideias se conectam
Ambas dependem do mesmo trabalho de base, então faça **uma vez**:

1. Limpar o repo (LICENSE, CI, dependências fixadas, remover logs/`teste.py`, unificar LLM).
2. Extrair o núcleo genérico (`simcore/`) separado do adaptador de F1.
3. Atualizar dados 2025/2026 e recalibrar.

Depois, duas trilhas em paralelo (cabem em ~1 pessoa, ~2 meses):
- **Trilha curta (F1):** newsletter semanal → valida demanda e gera audiência/histórico público.
- **Trilha longa (novo domínio):** case de manutenção preditiva com dado público → abre conversas B2B reais.

## Sequência recomendada
| Fase | Duração | Foco |
|---|---|---|
| 0 | 1–2 sem | Higiene do repo + `simcore` + dados atuais |
| 1 | 4–6 sem | Newsletter F1 (Ideia 2A) + case C-MAPSS (Ideia 3) |
| 2 | 1 sem | Revisão: go/no-go com as métricas de cada documento |
| 3 | contínuo | Dobrar a aposta na trilha que mostrou tração |

## Regras que valem para tudo
- Nada de recomendação de aposta pública; probabilidades e análise apenas.
- Comunicar incerteza e publicar calibração (é o diferencial).
- Antes de cobrar por qualquer coisa baseada em dados da F1, validar termos de uso/marca.
- Estimativas de mercado aqui são hipóteses a validar, não dados medidos.
