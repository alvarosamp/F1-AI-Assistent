# Visão multi-esporte (F1 + futebol + NBA) e ferramentas úteis

## Arquitetura
Um núcleo comum (`simcore`: modelo de estado, modelo de eventos, simulador, calibrador, explicador) + um **adaptador por esporte**. A newsletter consome as probabilidades calibradas de todos.

| Esporte | O que "entender" | Dados abertos/ferramentas encontrados |
|---|---|---|
| F1 | Degradação, estratégia, DNF | FastF1 (já em uso) |
| Futebol | Formações, padrões de time, ações com bola | kloppy (padroniza dados de tracking/eventos), mplsoccer (visualização), socceraction (valor de ações), StatsBomb open data, SkillCorner open data (9 jogos de tracking), Metrica sample data, floodlight, DataBallPy |
| NBA | Jogadas, lineups, qualidade de arremesso | nba_api (cliente não oficial, endpoints mudam), pbpstats (play-by-play com lineup em quadra), nba-stats-tracking |

Atenção:
- **Formações no futebol:** a busca não achou biblioteca aberta pronta para detecção de formação; só um slide de palestra citando o tema como pesquisa. Provavelmente será trabalho próprio (clustering de posições médias com tracking).
- **Tracking de futebol aberto é pouco** (poucos jogos); eventos (StatsBomb) são mais abundantes. Comece por eventos.
- **nba_api é não oficial** e pode quebrar; verifique termos de uso antes de monetizar. Dados de tracking de jogadores da NBA são restritos.
- Termos de dados de cada fonte devem ser checados antes de cobrar por qualquer saída.

## Ordem sugerida
1. Case de manutenção (em andamento) → valida o núcleo fora de esporte.
2. Extrair `simcore` e plugar F1 como adaptador.
3. Futebol (StatsBomb eventos: xG, P(resultado) por simulação, padrões de time).
4. NBA (pbpstats: lineups, ritmo, P(vitória) ao vivo).

## Skills / plugins de Claude relevantes
Resultados de diretórios comunitários (não oficiais; instalar com cautela e revisar o código):
- **ml-pipeline-workflow** (wshobson/agents) e **ml-pipeline** (jeffallan/claude-skills): pipelines de ML e otimização de hiperparâmetros.
- **machine-learning-engineer** (404kidwiz): scikit-learn, feature engineering, notebooks.
- Pacotes "machine-learning-ops" em claudepluginhub.com: muitos agentes/skills; instale só o necessário.
- Diretórios: claudemarketplaces.com (categoria data science), mcpmarket.com.

Já disponíveis nesta sessão e úteis: `engineering:testing-strategy` (testes de vazamento/calibração), `engineering:system-design` (desenho do `simcore`), `engineering:documentation` (READMEs), `marketing:email-sequence` e `marketing:content-creation` (newsletter), `product-management:write-spec`, `anthropic-skills:deep-research`, `dataviz` (gráficos de calibração).

Não verifiquei a segurança nem a qualidade dos skills comunitários; contagens de instalações/estrelas são auto-reportadas.
