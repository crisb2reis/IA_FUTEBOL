# PitchVision (`IA_futebol`)

Pipeline modular de Visão Computacional para análise de futebol em vídeos de transmissão estilo TV (YouTube ou MP4 local), projetado para evoluir para outros esportes coletivos.

## Arquitetura do Pipeline

1. **Ingestão (`ingestion/`):** baixa apenas o trecho desejado do YouTube via `yt-dlp` + `ffmpeg`.
2. **Segmentação & Filtro (`segmentation/`):** usa `PySceneDetect` para quebrar em cortes de câmera e filtra segmentos de plano aberto pela proporção de gramado em HSV e duração mínima.
3. **Detecção & Tracking (`tracking/`):** roda `Ultralytics YOLO` + `supervision.ByteTrack` isolado por segmento contínuo (sem vazar IDs através de cortes), com interpolação curta para falhas de detecção da bola.
4. **Separação de Times (`teams/`):** recorta o torso dos jogadores, remove pixels do gramado e agrupa em 2 times via `CIELAB + K-Means`, estabilizado por votação majoritária por `track_id`.
5. **Calibração & Projeção 2D (`calibration/` + `sports/`):** estima homografia quadro a quadro (via modelo de keypoints de campo ou âncoras manuais) e projeta posições no campo FIFA `105m x 68m`.
6. **Exportação (`export/`):** gera `tracks.parquet`, `summary.json` e `annotated.mp4` com minimapa 2D em Picture-in-Picture.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Uso Rápido

### Processar um trecho do YouTube
```bash
pitchvision run \
  --url "https://www.youtube.com/watch?v=SEU_VIDEO" \
  --start 00:01:00 \
  --duration 15
```

### Processar um arquivo MP4 local
```bash
pitchvision process-file --input caminho/para/clipe.mp4
```

### Modelo de detecção
O perfil padrão (`configs/default.yaml`, seção `detection`) usa `weights/footballdetm2.pt`, com as classes `player`, `goalkeeper`, `referee`, `ball` e `other`; a configuração mapeia as quatro primeiras para os papéis do tracking e ignora `other`. Esse arquivo não é incluído no Git. Se ele não existir no caminho configurado, a execução para com um erro que indica o caminho esperado. Coloque o arquivo nesse caminho ou ajuste `detection.model_path` (e `detection.class_map`, se as classes mudarem).

Para baixar um arquivo de pesos de um repositório do Hugging Face:
```bash
pip install -e ".[weights]"
python scripts/download_weights.py --hf-repo <org/repo> --filename best.pt --dest weights
```
O script só baixa o arquivo pedido (`--hf-repo` e `--filename`) para `--dest` (padrão `weights/`). Ele não baixa pesos de keypoints do campo. O modelo de keypoints é configurado separadamente em `calibration.keypoints_model_path` (padrão `weights/pitch_keypoints.pt`), precisa ser colocado manualmente nesse caminho e só é usado quando `calibration.mode` é `auto` ou `keypoints`.

Para trocar ou ajustar o modelo de detecção, veja o [guia de ajuste do modelo](docs/guia-ajuste-modelo.md).

### Interface Web (Next.js + FastAPI)
Instale as dependências extras da API e do frontend:
```bash
pip install -e ".[dev,api]"
cd frontend && npm install
```

Em um terminal, inicie a API Python:
```bash
pitchvision serve --host 127.0.0.1 --port 8000
```

Em outro terminal, inicie o frontend Next.js:
```bash
cd frontend
npm run dev
```
Acesse `http://localhost:3000` para colar links do YouTube, definir o trecho e acompanhar a análise tática com player de vídeo H.264 e tabela de rastreamento.

## Testes

```bash
pytest -v tests/
```
