# Guia: capturar a telemetria do F1 25 (Season Pack 2026)

Objetivo: descobrir o que o seu jogo envia de verdade, antes de decodificar qualquer campo.

## 1. No jogo (computador do jogo)
Configurações de telemetria, seção "Telemetria por UDP":

| Item | Valor |
|---|---|
| Telemetria por UDP | Sim |
| Modo de transmissão por UDP | **Não** (estava Sim) |
| Endereço IP do UDP | **IP do computador do projeto** (estava 127.0.0.1) |
| Porta de UDP | 20777 |
| Taxa de envio de UDP | 20 Hz |
| Formato de UDP | 2026 (já está certo) |

`127.0.0.1` é o próprio computador do jogo, por isso nada chegaria ao outro.

## 2. Descobrir o IP do computador do projeto
- Windows: abra o Prompt e rode `ipconfig`. Use o "Endereço IPv4" (algo como 192.168.x.x).
- Mac: `ipconfig getifaddr en0` (Wi-Fi). Se vier vazio, tente `en1`.

Os dois computadores precisam estar na mesma rede.

## 3. Liberar a porta (computador do projeto)
Windows (Prompt de Comando ou PowerShell **como administrador**):

```
netsh advfirewall firewall add rule name="F1 UDP 20777" dir=in action=allow protocol=UDP localport=20777
```

Mac: se aparecer o aviso "aceitar conexões de rede de entrada para Python", aceite.

## 4. Rodar o script (computador do projeto)
Copie `capture.py` para uma pasta e rode (use `python` no Windows se `python3` não existir):

```
python3 capture.py --seconds 90
```

Depois entre numa sessão no jogo (treino ou corrida) e dê algumas voltas. O script termina sozinho depois de 90 s, ou com Ctrl+C.

## 5. O que me mandar
Cole aqui o resumo impresso no fim (formatos, pacotes por tipo, taxa por segundo, tamanhos, perda estimada). O arquivo `captura.bin` fica na mesma pasta, e podemos usá-lo depois.

## Se der errado
- **Nada chega:** conferir o IP no jogo, o firewall, e se o broadcast está em Não. Teste também se os dois computadores se enxergam (`ping` do IP do projeto a partir do computador do jogo).
- **Números estranhos no resumo:** o script assume o cabeçalho do F1 23 e do F1 24, e o formato 2026 pode ter mudado isso. Mande o resumo assim mesmo.
- **Perda alta de pacotes:** o Wi-Fi pode ser a causa. Teste conectar o receptor por cabo.
- **Lag online no jogo:** se notar lag em corridas online com o UDP ligado, desligue o UDP nesses momentos (houve relatos de usuários).

## Lembrete do plano
1. Captura (esta etapa) → 2. Decodificar os pacotes úteis → 3. Regras ao vivo (frear, asa, pneu) + voz local → 4. LLM só no resumo das últimas 5 voltas.
