# Desenho: Engenheiro de corrida para o F1 25 (opção B, aprende das suas voltas)

*Status: rascunho para aprovação. Nada deste desenho foi construído ainda.*

## Intenção e por quê
Construir um "engenheiro de corrida" que escuta a telemetria do F1 25 em tempo real e fala com você (o piloto) durante a corrida, e que depois resume o desempenho. O objetivo do projeto é **alcance**: gerar conteúdo que qualquer fã de F1 queira ver (vídeos curtos com o engenheiro comentando), mais do que dinheiro. O mesmo núcleo deve servir depois para outros esportes.

## Metas
1. Receber a telemetria UDP do jogo (formato 2026) em outro computador.
2. Aprender, **das suas próprias voltas**, o mapa de curvas de cada pista: pontos de freada, velocidade mínima e saída de cada curva.
3. Falar ao vivo, com frases curtas e regras fixas, sem usar LLM no caminho ao vivo.
4. Chamar o LLM só para resumir a cada ~5 voltas e no fim da sessão.
5. Gravar tudo para reproduzir depois (sem precisar do jogo).

## Não-metas (por enquanto)
- Previsão de resultado de corrida (o modelo de previsão do projeto de F1 fica fora).
- Controle do jogo, ou qualquer coisa que dê vantagem em corridas online.
- Dashboard bonito, edição automática de vídeo.
- Suporte a outros jogos ou esportes (só o formato do núcleo deve permitir isso depois).

## Anti-metas (o que seria fracasso mesmo funcionando)
- O engenheiro fala demais ou na hora errada e atrapalha quem dirige.
- Dar conselho errado com confiança (por exemplo, "freie mais tarde" em curva onde isso causa acidente).
- Copiar código de projetos sem licença.

## Restrições
- Jogo no PC; o projeto roda em **outro computador na mesma rede** (Mac, IP 192.168.0.111). UDP em 20 Hz, formato **2026**, porta 20777.
- Decodificador **escrito do zero**: só os projetos com licença MIT/Apache podem ter código reaproveitado.
- Custo de LLM baixo: poucas chamadas, entradas pequenas.
- Os campos de pneu interno e pressão não variam no jogo, então não servem de base para regras.

## Abordagens consideradas
- **A. Volta fantasma:** comparar com a melhor volta ponto a ponto por distância. Simples, mas só fala em "metros".
- **B. Mapa de curvas aprendido (escolhida pelo usuário):** detecta curvas, numera e agrupa suas voltas por curva. Mais trabalho, mas permite falar em "curva 3" e gera melhores resumos para o LLM.
- **C. Modelo de ML para decidir onde frear:** descartada: poucos dados e difícil de explicar.
O usuário escolheu a B. Proposta de construção: usar os dados da A como base, para ter algo funcionando cedo.

## Decisões já tomadas pelo usuário
- Regras fixas ao vivo; LLM só em resumos (a cada ~5 voltas e no fim).
- Aprender das próprias voltas do usuário (e não cadastrar pistas à mão).
- Opção B (mapa de curvas aprendido).
- Formato do jogo: F1 25 com Season Pack, formato UDP 2026.
- O engenheiro pode **descrever e também mandar fazer** ("freie mais tarde"), não só comparar.

## Regras de segurança para as ordens (minha proposta, para o usuário aprovar)
Como ordens errôneas são o maior risco (anti-meta), elas só saem quando:
1. Há **prova nos seus dados**: em pelo menos 3 voltas válidas você foi mais rápido naquela curva com o comportamento sugerido, e o melhor tempo da curva veio dessa forma.
2. O pedido é **pequeno**: ajusta uma fração da diferença (por exemplo, "freie 5 m mais tarde"), nunca a diferença toda de uma vez.
3. A frase diz de onde vem a ordem: "na sua melhor volta, você freou aqui".
4. Não há ordens depois de dano no carro, volta inválida repetida ou bandeira vermelha.
5. Cada ordem só repete depois de 2 voltas e some se você já está igual à referência.
Ordens de **estado** (poupar pneu, freio quente) usam os limites do guia do carro e valem sem o histórico de voltas.

## Minhas decisões (o usuário pode trocar)
- Linguagem: Python 3.11 (já instalado no Mac); decodificador com `struct`.
- Gravar os pacotes brutos (arquivo `.bin` como o atual) para reprodução e testes.
- Voz: síntese local (por exemplo, a voz do macOS), por latência e custo. Idioma: português do Brasil.
- O engenheiro fala **no máximo uma vez por curva e depois da curva** (na reta). Avisos de antecipação só em poucos pontos e nunca no meio de uma curva.
- A referência (a "melhor volta" por curva) vale **por pista e por setup**: o setup vem no pacote 5, e mudar o setup cria uma nova referência.
- Voltas inválidas, voltas com pit e voltas de saída/entrada dos boxes não entram no aprendizado.
- Detecção de curva: trecho em que o freio passa de um limite e a velocidade cai, com velocidade mínima local (limites a ajustar com os seus dados).
- Resumo do LLM: recebe um JSON pequeno (tempo por curva, desgaste, consistência) e devolve poucas frases.

## Dados que já temos
Captura real de 90 s (13.852 pacotes) com os campos decodificados: velocidade, freio, acelerador, marcha, direção, distância na volta, número da volta, setor, posição, combustível, desgaste de pneus, ERS e temperatura de freios. Detalhes em `spike-captura/` e `07-guia-do-carro-f1-25.md`.

## Partes do sistema (para o construtor)
1. **Receptor e gravador UDP.**
2. **Decodificador** dos pacotes úteis (telemetria, volta, status, dano, sessão, setup, histórico de sessão, evento).
3. **Armazenamento de voltas** por pista e setup (distância → velocidade, freio, acelerador).
4. **Detector e aprendiz de curvas.**
5. **Motor de regras e fila de falas** (prioridade, intervalo mínimo, regras de silêncio).
6. **Voz local.**
7. **Resumo por LLM** (a cada 5 voltas e no fim).
8. **Ferramenta de reprodução** para testar com capturas.

## O que fica para o construtor decidir
Estrutura de pastas, formato de armazenamento (arquivos ou banco simples), bibliotecas de áudio, e ajuste fino dos limites de detecção, a partir dos dados.

## Como saberemos que funciona (critérios)
- Reproduzindo a captura, o decodificador gera valores plausíveis (já validado em 4 tipos de pacote).
- Em 3 sessões de pelo menos 5 voltas na mesma pista, o sistema encontra o mesmo número de curvas de forma estável.
- O engenheiro nunca fala dentro de uma curva e fala no máximo uma vez por curva.
- O resumo do LLM aponta curvas onde você perde tempo, e você concorda que elas são mesmo as piores.

## Chamadas minhas após a revisão (o usuário pode trocar)
- **Primeira volta numa pista nova:** o engenheiro fica em silêncio sobre curvas (só avisos de estado) e aprende. A referência passa a valer depois de 3 voltas válidas.
- **Referência:** a base é a melhor volta válida inteira (por pista e por setup). O "potencial" (melhor tempo por curva entre várias voltas) é mostrado só no resumo, e **não** é usado como meta ao vivo, porque pode ser impossível de juntar numa volta. O clima seco/molhado separa referências; o composto de pneu, por ora, não.
- **Curvas:** retas de alta velocidade sem freio e curvas feitas só levantando o pé não contam. Chicane = duas curvas. A numeração é a aprendida (1, 2, 3...), com um nome opcional que o usuário pode dar. Se o número de curvas mudar entre sessões, renumera pela referência mais antiga. Teste com a contagem oficial das pistas que o usuário usar.
- **Tempo de fala:** frases de até ~3 s (cerca de 8 palavras). Fila de 1 frase; se ficar velha por mais de 3 s ou outra curva começar, descarta. Frases comuns pré-geradas em áudio para não ter atraso.
- **Reprodução:** modos "rápido" (testes) e "tempo real" (para ouvir o engenheiro como na corrida).
- **LLM:** padrão na API da Anthropic com um modelo pequeno (barato), chave numa variável de ambiente. Se falhar ou estiver sem rede, o resumo não é gerado e os números ficam salvos num arquivo.
- **Validação dos pacotes:** só 4 tipos foram validados (telemetria, volta, status, dano). O pacote de setup, de histórico e de evento serão validados com uma nova captura, que deve incluir voltas completas, um pit stop e uma volta inválida. É a primeira tarefa do construtor.

## Respostas do usuário e consequências
1. **O engenheiro pode mandar fazer** (com as regras de segurança acima).
2. **Sessões: treino livre e Time Trial** (sem corrida por enquanto).
   - Sem corrida, o sistema não precisa tratar safety car, largada nem estratégia de pit entre carros. Isso simplifica a primeira versão.
   - Treino livre pode ter outros carros na pista (tráfego): voltas com tráfego forte podem ser marcadas como "sujas" e não entrar na referência (decisão minha, ajustável).
   - O Time Trial já tem melhor volta pessoal e fantasma do próprio jogo (pacote 14, índices de PB e rival no pacote de volta). Por ora o engenheiro aprende das suas voltas e **não** usa esses dados, mas fica registrado como extensão possível.
   - Pista: o usuário não nomeou. A captura existente parece ser de Bahrein (pista com 5.408 m, id 3 no pacote de sessão). Isso é uma inferência, não confirmada. O construtor testa primeiro com a pista que o usuário usar.
3. **LLM: API da Anthropic**, modelo pequeno, chave do usuário em variável de ambiente.
4. **Voz: alto-falante do Mac.**

## Status: pronto para aprovação do usuário.

## Fora deste desenho
- Conteúdo dos vídeos: fica para uma segunda etapa.
