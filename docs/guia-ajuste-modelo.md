# Guia: ajustar ou trocar o modelo de detecção

Este guia explica quando vale ajustar (fine-tune) o modelo de detecção do PitchVision, como trocar os pesos e como as classes do modelo viram papéis no tracking. Ele não muda código; as referências são ao estado atual do repositório.

## 1. Quando faz sentido ajustar o modelo

Ajuste só quando a detecção for o gargalo. Antes, confirme no `tracks.parquet` (ver seção 5) que o problema é de detecção e não de tracking, calibração ou classificação de times.

Sinais comuns de que o modelo precisa de ajuste:

- Jogadores distantes ou pequenos (planos abertos) não são detectados. O `configs/high_recall.yaml` existe para isso, mas é mais lento em CPU.
- Goleiro ou árbitro são confundidos com jogador, ou não são detectados. Hoje eles chegam como classes próprias do modelo `footballdetm2.pt`.
- Bola com muitas falhas. O tracking interpola até `tracking.ball_max_interp_gap` quadros, mas buracos longos continuam.
- Classes que o pipeline não usa (por exemplo, `other`) gerando ruído. Hoje elas já são descartadas, então isso raramente justifica ajuste.

Se o problema for só o limiar de confiança, teste primeiro `detection.person_conf`, `detection.ball_conf` e `detection.imgsz` em `configs/default.yaml`. Isso é mais barato que treinar.

## 2. Como trocar `detection.model_path`

A chave fica em `configs/default.yaml`, seção `detection`:

```yaml
detection:
  model_path: weights/footballdetm2.pt
  imgsz: 640
  person_conf: 0.30
  ball_conf: 0.15
  iou_threshold: 0.50
  class_map:
    0: player
    1: goalkeeper
    2: referee
    3: ball
```

Passos:

1. Coloque o arquivo de pesos (`.pt`) em um caminho local. A pasta `weights/` está no `.gitignore` (`weights/*.pt`), então os pesos não vão para o Git.
2. Ajuste `detection.model_path` para esse caminho. Pode ser relativo ao diretório de execução ou absoluto.
3. Ajuste `detection.class_map` para os índices das classes do novo modelo (ver seção 3). Esse passo é obrigatório se a ordem ou os nomes das classes mudarem. Se um id do `class_map` não existir no modelo, a execução para com erro (seção 3).
4. Use um arquivo de configuração próprio em vez de editar o padrão, se for comparar modelos:

   ```bash
   pitchvision process-file --input caminho/para/clipe.mp4 --config caminho/para/minha_config.yaml --output-dir data/runs/teste-modelo
   ```

   `--config` e `--output-dir` existem em `src/pitchvision/cli.py`.

Para baixar um arquivo de pesos de um repositório do Hugging Face, use `scripts/download_weights.py`:

```bash
pip install -e ".[weights]"
python scripts/download_weights.py --hf-repo <org/repo> --filename best.pt
```

O script só baixa o arquivo pedido, para `weights/` por padrão (`--dest`). Ele não baixa pesos de keypoints do campo, que são configurados em `calibration.keypoints_model_path`. Depois, aponte `detection.model_path` para o arquivo baixado.

### Padrão do código e arquivo de configuração ausente

O código tem o mesmo perfil de `configs/default.yaml` como padrão da seção `detection` (`weights/footballdetm2.pt` com as classes 0 a 3). Um teste confirma que os dois coincidem. Assim, omitir a seção `detection` não troca o modelo por um modelo COCO.

Se o modelo configurado não existir, `ObjectDetector` levanta `FileNotFoundError` com o caminho esperado e a referência ao README. Não há fallback para outro modelo.

Se `configs/default.yaml` não existir no diretório de execução (usado pela API para os presets e pelo CLI sem `--config`), o código registra um aviso `WARNING` dizendo que os valores padrão do código estão em uso. Confira esse aviso no log se os resultados não baterem com o YAML.

## 3. Como o `class_map` vira papéis no tracking

O fluxo, em `src/pitchvision/tracking/detector.py` (classe `ObjectDetector`):

1. `ObjectDetector.__init__` carrega o modelo com `YOLO(detection.model_path)` e calcula os ids permitidos a partir das chaves de `class_map`.
2. Em `detect_frame`, a predição é feita com `classes=` apenas com esses ids. Classes fora do `class_map` nunca voltam do modelo.
3. Para cada caixa restante, o id é convertido em papel com `class_map.get(cid)`. Se o id não estiver no mapa, a caixa é descartada.
   Antes disso, ao carregar o modelo, `validate_class_map` confere os ids do `class_map` contra `model.names`. Um id que o modelo não tem (por exemplo, `32` em um modelo COCO, onde a bola é `32` mas o perfil de futebol usa `3`) levanta `ValueError` com a lista de ids e classes do modelo. Isso evita rodar sem a classe nenhuma vez.
4. Limiar por papel: `ball` usa `detection.ball_conf`; todos os outros papéis (`player`, `goalkeeper`, `referee`) usam `detection.person_conf`.
5. O resultado é um `FrameDetections` com `roles` como texto (`player`, `goalkeeper`, `referee`, `ball`).

Normalização e validação de papéis (`DetectionConfig` em `src/pitchvision/config.py`):

- Os nomes do `class_map` são convertidos para minúsculas e sem espaços nas bordas (`" Player "` vira `player`).
- Só são aceitos `player`, `goalkeeper`, `referee` e `ball` (constante `DETECTION_ROLES`). Qualquer outro valor, como `other` ou `spectator`, gera erro de validação de configuração. Para ignorar uma classe, não a coloque no `class_map`.
- Um `class_map` vazio também é erro.

O que acontece com classes não mapeadas, como `other`:

- O modelo não as devolve (filtro `classes=`), e mesmo que devolvesse, `class_map.get` retornaria `None` e a caixa seria descartada.
- Não há log nem contador para isso. Se quiser saber quantas caixas foram descartadas, é preciso medir (ver seção 5).

Depois da detecção, o tracking (`src/pitchvision/tracking/tracker.py`) só trata como pessoa os papéis de `PERSON_ROLES` (`player`, `goalkeeper` e `referee`). A bola é tratada à parte. Qualquer outro papel no tracker gera `ValueError` ("Papel desconhecido no tracking"), em vez de ser tratado como jogador em silêncio. Isso só acontece se a configuração for contornada, porque a validação do `class_map` já barra papéis desconhecidos antes.

Os papéis são usados por nome em outros pontos: `PERSON_ROLES` em `tracker.py`, `teams/classifier.py` (o árbitro não recebe time) e `sports/football.py` (cor do árbitro). Por isso, o nome precisa ser exatamente um dos quatro papéis aceitos.

## 4. O que muda e o que não muda

Muda apenas a **detecção**: os pesos, o `imgsz`, os limiares e o `class_map`.

Não muda (com o mesmo código e as mesmas configurações de tracking, calibração e métricas):

- Regras de tracking: `tracking.*` (BoT-SORT ou ByteTrack, GMC, buffers, `min_track_frames`, `stitch_*`, interpolação da bola). O tracker recebe caixas e papéis e aplica as mesmas regras.
- Segmentação e filtro por campo (`segmentation.*`).
- Calibração e homografia (`calibration.*`, incluindo `keypoints_model_path`, que é outro modelo e outro arquivo).
- Times (`teams.*`), eventos (`events.*`) e métricas e relatórios derivados do `tracks.parquet`.

Cuidado: as métricas dependem da detecção. Um modelo melhor pode mudar números como contagem de jogadores, cobertura da bola e estatísticas por time, mesmo com o mesmo código. Compare sempre com a mesma configuração de tracking.

## 5. Como validar

### 5.1 Suíte de testes

Na raiz do repositório:

```bash
pytest -v tests/
```

Os testes não dependem dos pesos reais, então passar na suíte confirma só que o código continua consistente. A qualidade do modelo precisa de análise com vídeo (passo 5.2).

### 5.2 Análise curta: contagem de detecções por papel

1. Processe o mesmo clipe com a configuração antiga e com a nova (dois `--output-dir` diferentes).
2. Leia `tracks.parquet` de cada saída e conte as linhas por `role`. Use apenas registros reais, sem interpolação (`is_interpolated == False`), porque a bola interpolada não é detecção.

```python
import pandas as pd

for caminho in ["data/runs/antigo/tracks.parquet", "data/runs/novo/tracks.parquet"]:
    df = pd.read_parquet(caminho)
    reais = df[~df["is_interpolated"]]
    print(caminho)
    print(reais.groupby("role").size())
```

Os nomes de colunas (`role`, `is_interpolated`, `track_id`, `frame_id`) vêm de `write_tracks_parquet` em `src/pitchvision/export/writers.py`.

Observação: `tracks.parquet` contém os registros depois do tracking e da suavização de papéis, não as caixas brutas do detector. Se o objetivo for medir só a detecção, use `scripts/benchmark_tracking.py` com anotações YOLO (`--gt-yolo-dir`) ou MOT (`--gt-mot`), que o próprio script documenta.

Interprete a comparação assim: se a contagem de `goalkeeper` ou `referee` mudar muito sem mudança visível no vídeo, o `class_map` provavelmente está com o índice errado.

## 6. Checklist

- [ ] Pesos em caminho local, fora do Git (`weights/`).
- [ ] `detection.model_path` aponta para o arquivo certo.
- [ ] `detection.class_map` tem os índices das classes do modelo novo. Os ids existem em `model.names` (senão a execução para com erro).
- [ ] Os papéis do `class_map` são `player`, `goalkeeper`, `referee` ou `ball`.
- [ ] Se aparecer o aviso de `configs/default.yaml` não encontrado, a execução está usando os padrões do código; confira se é isso que você quer.
- [ ] `pytest -v tests/` passa.
- [ ] Contagem por papel comparada no mesmo clipe, com interpolação excluída.
