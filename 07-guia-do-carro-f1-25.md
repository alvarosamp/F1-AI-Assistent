# Guia do carro no F1 25: o que muda quando você mexe em cada coisa

## Como ler este guia
- As fontes são guias de comunidade (Traxion, Pacedex, F125game) e as regras reais da F1 de 2026. **Nenhuma é oficial da EA** e nenhuma mostra testes com telemetria. Onde elas discordam, eu marco **[FONTES DISCORDAM]**: nesses casos a única resposta confiável é testar no seu carro.
- Marquei com **[geral]** o que é conhecimento geral de corrida, não confirmado nas fontes.
- A coluna "Onde ver na telemetria" usa os campos que o seu jogo já envia (pacotes que decodificamos). Isso permite ao engenheiro **medir** o efeito de cada mudança em vez de confiar em opinião.
- O pacote de setup (id 5) mostra o setup que o carro está usando, então dá para registrar o setup junto de cada volta.

---

## 1. Aerodinâmica

| Parâmetro | Aumentar | Diminuir | Custo | Onde ver |
|---|---|---|---|---|
| **Asa dianteira** | Mais aderência na frente, vira mais na entrada, alivia o understeer | Menos aderência na frente, mais velocidade de reta | Mais arrasto (menos velocidade final) e aquece mais os pneus dianteiros | Velocidade máxima nas retas (id 6), temperatura dos pneus dianteiros |
| **Asa traseira** | Traseira mais estável, menos oversteer, poupa pneus traseiros | Traseira mais solta, mais velocidade final | Arrasto | Velocidade máxima, desgaste dos pneus traseiros (id 10) |

**[FONTES DISCORDAM]** sobre a asa dianteira: um guia diz que mais asa na frente *causa* oversteer, e outros dois dizem que mais asa na frente *reduz* understeer. Teste: mude 2 cliques na dianteira e observe se o carro entra melhor ou fica solto atrás.

## 2. Diferencial

| Parâmetro | Aumentar | Diminuir | Onde ver |
|---|---|---|---|
| **Diferencial com acelerador (on-throttle)** | Traseira "trava" mais rápido ao acelerar: mais tração, saídas mais nervosas, mais patinada | Mais suave e perdoa, mas menos tração | Aceleração nas saídas de curva (id 6: acelerador, velocidade), desgaste traseiro |
| **Diferencial sem acelerador (off-throttle)** | Entrada de curva mais estável (segundo dois guias) | Entrada mais viva, carro mais solto | Direção (steer) e velocidade na entrada, correções do volante |

**[FONTES DISCORDAM]** no diferencial sem acelerador: um guia diz o oposto dos outros dois (que "mais" gira mais). Valor inicial do diferencial com acelerador também varia muito (50–60% até 100%). Teste antes de confiar.
Dica citada: o diferencial sem acelerador pode ser mexido durante a corrida para compensar o carro mais solto conforme o combustível acaba.

## 3. Suspensão e barras estabilizadoras

| Parâmetro | Mais rígido / mais alto | Mais macio / mais baixo | Onde ver |
|---|---|---|---|
| **Suspensão dianteira** | Resposta mais rápida, menos "batida no chão", mais quica | Mais aderência mecânica, absorve zebras | Estabilidade em zebras e lombadas |
| **Suspensão traseira** | Idem | Melhor tração (fonte diz que o jogo parece favorecer traseira bem macia) | Tração nas saídas |
| **Barra estabilizadora dianteira** | Menos rolagem, troca de direção rápida, tende a understeer | Mais aderência em curvas lentas | Understeer em curvas lentas |
| **Barra estabilizadora traseira** | Tende a oversteer; pode esquentar o pneu traseiro | Ajuda a tração e reduz oversteer | Temperatura e desgaste traseiros |
| **Altura dianteira / traseira** | Mais alta evita bater o assoalho e quicar; menos downforce | Mais baixa: mais downforce e menos arrasto, mas arrisca bater | Quicadas, dano no assoalho (id 10) |

Altura traseira maior que a dianteira cria "rake" e reduz o understeer em alta velocidade (uma fonte). Um guia dá 20 na frente e 45 na traseira como ponto de partida. As fontes concordam nas trocas, mas os valores são de uma pessoa, não validados.

## 4. Pneus: camber, toe e pressão

| Parâmetro | Efeito | Custo |
|---|---|---|
| **Camber (inclinação)** mais negativo | Mais aderência em curva | Esquenta e desgasta o pneu (principalmente a borda interna) |
| **Toe (convergência)** maior | Entrada mais afiada ou carro mais estável | Arrasto, calor e desgaste; fontes dizem que perto de zero é mais seguro |
| **Pressão** | Muda a área de contato, o calor e o desgaste | Ver abaixo |

**[FONTES DISCORDAM]** em camber (um guia vê "grip grátis", outro vê calor e desgaste) e em pressão: para pneu quente, um diz subir a pressão e outro diz baixar. Um terceiro diz que no jogo pressão alta rende mais. **Teste:** mude uma coisa por vez e veja a temperatura do pneu (id 6) e o desgaste por volta (id 10).

---

## 5. Frenagem

| Ajuste | O que faz | Onde ver |
|---|---|---|
| **Pressão de freio** | 100% freia mais forte; baixar reduz o travamento (95–98% se travar) | Queda de velocidade por metro quando o freio está acionado (id 6) |
| **Distribuição de freio (bias)** | Mais para frente é estável mas trava a frente; mais para trás gira mais, mas solta a traseira. Pneu dianteiro gasto ou tanque cheio pedem bias mais para trás. Pode ser mudada com o carro andando | Travamento e desgaste dianteiro; temperatura do freio por roda (id 6) |
| **Freio-motor (engine braking)** | Nenhuma fonte cobriu. **[geral]** mais freio-motor ajuda a frear e muda a estabilidade na entrada | A medir |

Valores de partida das fontes (discordam): bias de 53% (um guia) contra 55–57% (outro).

**Técnica** (uma fonte): trail braking suave, soltando o freio conforme adiciona volante, em vez de frear tarde e de forma brusca. Frear demais e travar gasta pneu.

**O que você já tem de dados:** na sua captura, a temperatura dos freios variou de 271 a 940 °C. O engenheiro pode avisar quando um freio fica quente demais ou trava.

---

## 6. Desgaste e temperatura dos pneus

- **Janela de temperatura** (superfície): cerca de 85 a 105 °C, segundo um guia **sem citar fonte**. Acima disso o pneu superaquece e desgasta mais. Abaixo, não dá aderência.
- **O que mais desgasta (uma fonte):** derrapar. Também desgastam: zebras altas e serrilhadas, giro de roda na saída, volante em "serra" (correções) e tanque cheio.
- **O que reduz o desgaste (fontes):** trail braking suave, acelerar gradualmente, e fazer o pneu esquentar na volta de saída dos boxes.
- **No seu jogo:** o desgaste por roda aparece em %, no pacote de dano (id 10). Na sua captura, de 0,2% a 4,8% depois de poucos minutos. A temperatura de superfície varia (58 a 106 °C), mas **a temperatura interna e a pressão ficaram constantes**, então o jogo provavelmente não as simula nesse modo: regras com elas não valem a pena.
- **Compostos (macio, médio, duro):** as fontes lidas quase não descrevem o comportamento. O pacote de status mostra o composto como um número (no seu caso 18 para o real e 16 para o visual), mas não sei qual composto cada número é. **[a confirmar no jogo]**

## 7. Combustível e ERS

- **Combustível:** mais peso deixa o carro mais lento em tudo, desgasta mais pneu e freio e piora a frenagem. Para classificar, use pouco; para corrida, mais. Conforme queima, o carro fica mais solto.
- **ERS (bateria híbrida):** na sua captura a bateria foi até 4 MJ e o limite de recuperação por volta é 2 MJ. Uma fonte diz para usar o ERS nas retas e evitar patinar na saída, porque desperdiça bateria e pneu. As fontes lidas não explicam os modos de uso (deploy) do jogo. **[a medir]**

## 8. Regras de 2026 (aerodinâmica ativa e modo de ultrapassagem)
Nas regras reais de 2026, o DRS foi substituído por asas que alternam entre **modo curva** (mais downforce) e **modo reta** (menos arrasto), e por um **modo de ultrapassagem**, que dá energia extra quando você está a até 1 s do carro à frente. Valores exatos variam entre as fontes.
**No seu jogo:** os campos do pacote 16 vieram **zerados** e o campo de regulamento 2026 também. A sessão provavelmente usou um carro de 2025. Para ver aerodinâmica ativa na telemetria, teste com um carro de 2026.

---

## 9. Como testar uma mudança (para o engenheiro medir)
1. Mesmo combustível, mesmo pneu, mesma pista.
2. **Uma mudança por vez**, de 1 a 2 cliques.
3. Pelo menos 5 voltas limpas por teste (as fontes sugerem de 5 a 10).
4. Comparar: tempo de volta, velocidade máxima, temperatura e desgaste dos pneus, e onde você freia.
5. O engenheiro registra o setup junto de cada volta, para a "volta fantasma" de referência ser sempre de um setup comparável.

## 10. O que ainda não sei
- Freio-motor, lastro (ballast) e os modos de ERS: nenhuma fonte cobriu.
- Comportamento por composto de pneu e duração de stint.
- Os valores das fontes podem ter mudado com atualizações depois de junho de 2025.
- Uma das páginas (simracingsetup.com) recusou a leitura automática.

## Fontes
- [Traxion: F1 25 setup guide](https://traxion.gg/f1-25-setup-guide/)
- [Pacedex: F1 25 setup guide](https://pacedex.com/f1-25-setup-guide/)
- [F125game: pneus e dicas de setup](https://www.f125game.com/car-setup-fundamentals/f125-tire-wear-and-setup-tips/)
- [The Race: termos de 2026 (boost, overtake, active aero)](https://www.the-race.com/formula-1/boost-overtake-mode-active-aero-recharge-key-2026-terms-explained/)
- Seus dados: `captura.bin` (sessão de 90 s decodificada neste projeto)
