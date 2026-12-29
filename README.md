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

## Como a velocidade é calculada

A velocidade é estimada a partir da posição do jogador no campo, em metros (`x_2d`, `y_2d`, referencial 105 m × 68 m), obtida pela homografia. A regra de passo está em `src/pitchvision/sports/metrics.py` (`_accepted_steps` e `iter_track_steps`) e é usada também por `compute_physical_metrics`, pelo controle de espaço (`compute_pitch_control`) e pela carga por faixa de velocidade (`src/pitchvision/sports/load.py`). Os limites vêm de `AnalyticsConfig` em `src/pitchvision/config.py`.

- **Passo entre quadros:** para cada jogador (`segment_id`, `track_id`), ordenado por quadro, a distância é `d = hypot(Δx, Δy)` entre quadros consecutivos.
- **Velocidade:** `v = d / Δt`, com `Δt` em segundos (diferença de `timestamp_s`). Distância total é a soma dos `d` aceitos; velocidade média é `distância / soma dos Δt` aceitos.
- **Sem suavização:** a velocidade é a diferença finita entre quadros válidos consecutivos, sem filtro sobre a série de velocidades. A única suavização temporal do pipeline está na homografia (EMA com `ema_alpha = 0,35`, padrão de `CalibrationConfig` em `src/pitchvision/config.py`), que estabiliza as posições projetadas.
- **Descarte de passos implausíveis:** um passo é descartado se:
  - `Δt <= 1e-3` s ou `Δt > max_step_gap_s` (padrão 1,0 s): lacunas longas de rastreamento não viram deslocamento;
  - `v > max_speed_mps` (padrão 12,5 m/s).
  - `|a| > max_accel_mps2` (padrão 10,0 m/s²): `a = (v - v_anterior) / Δt_médio`, calculada só entre dois passos consecutivos que já passaram pelos dois testes anteriores. Um passo sem passo anterior válido não tem aceleração e não é testado por esse limite.
  - Um passo descartado não entra na distância, na velocidade média ou máxima, no sprint nem nas faixas de carga. Na velocidade de controle de espaço, o passo descartado recebe velocidade zero.
- **Sprint:** um passo conta como sprint quando é aceito e `v >= sprint_threshold_mps` (padrão 7,0 m/s). `sprint_distance_m` soma as distâncias desses passos. `sprint_count` conta os blocos: um bloco continua só enquanto o passo seguinte existe e também é sprint aceito. Um passo descartado entre dois sprints encerra o primeiro bloco e começa outro.
- **Conversão:** `km/h = m/s × 3,6`. Assim, o limiar de sprint de 7,0 m/s equivale a 25,2 km/h e o limite de descarte de 12,5 m/s equivale a 45 km/h.
- **Quadros sem homografia:** quadros sem homografia válida não têm `x_2d`/`y_2d` e são removidos antes do cálculo (`_valid_projected_players`). Eles são pulados, não tratados como velocidade zero. Por isso, o passo entre dois quadros válidos usa o `Δt` real e só é contado se `Δt <= max_step_gap_s`.

## Cobertura de calibração

O resumo (`summary.json`) traz `calibration_coverage`: fração dos quadros processados em trechos de plano amplo que têm homografia válida, no total e por segmento. O denominador é a contagem de quadros processados por segmento, não apenas os quadros com entidades detectadas. Análises antigas, ou reprocessadas a partir do parquet, não têm essa contagem e exibem cobertura "sem dados" (nunca 0%).

O limite de aviso `calibration.min_coverage_warn` (padrão `0.5`) é um valor inicial configurável, sem validação empírica. Ajuste-o com base em análises reais antes de tratá-lo como referência.

## Testes

```bash
pytest -v tests/
```
