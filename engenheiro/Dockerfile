FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Saída dos resumos do LLM (montada como volume no compose).
RUN mkdir -p /app/out
WORKDIR /app/out

# UDP do jogo (20777) e painel web (8765). A exposição real é controlada
# pelo compose: o painel só fica acessível em 127.0.0.1 do Mac.
EXPOSE 20777/udp 8765

# Sem áudio no container (não há `say`); o painel mostra as frases.
ENTRYPOINT ["python", "-m", "engenheiro"]
CMD ["live", "--no-voice", "--web", "8765", "--web-host", "0.0.0.0"]
