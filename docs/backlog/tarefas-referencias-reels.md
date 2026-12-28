# Tarefas a partir de três reels de referência (análise de 2026-12-28)

Referências analisadas (perfis públicos, lidos sem login):

- **Reel A** (`DhIoRd8BfWy`, @dylanc0des): não é sobre futebol. Trata de data science e estudo. Sem aplicação direta ao PitchVision.
- **Reel B** (`Dg-IzCahKFK`, @sujar.tech): "Pitch Replay". Bola marcada no vídeo e no quadro tático, na mesma frame. Trajetórias de jogadores, mapas de calor e estimativas de posse, passes e velocidade. Código oferecido por comentário.
- **Reel C** (`Dg2SmyTI774`, @whdan.vision): análise a partir de transmissão de TV, sem sensores nos jogadores. Mapeia cada pixel para o campo com câmera em movimento. Pensado para academias, scouts e mídia.

## Comparação com o estado atual

| Recurso | Reels B/C | PitchVision hoje | Situação |
|---|---|---|---|
| Vídeo anotado com minimapa | sim | `annotated.mp4` com minimapa em PiP | já existe |
| Vídeo e quadro tático sincronizados na web | sim | `AnalysisViewer` mostra o vídeo, `TacticalMinimap` tem controles próprios | parcial |
| Bola no quadro tático | sim (marcador amarelo) | `TacticalMinimap` filtra `role === "ball"` | falta |
| Trajetórias (rastro) dos jogadores | sim | não há | falta |
| Mapa de calor | sim | planejado em `tarefas-metricas-jogador.md` (M3) | em backlog |
| Posse, passes e velocidade estimados | sim | posse aparece no PiP e no `momentum`; passes e velocidade existem no backend | parcial na web |
| Mapeamento de câmera em movimento | sim (ponto central do reel C) | homografia quadro a quadro em `calibration/` | já existe; falta mostrar confiança |
| Código aberto / exportação para terceiros | oferecido | não se aplica por ora | decisão de produto |

## R0. Posições por quadro na API (pré-requisito de R1 a R4)
- Motivo: `TrackAggregateRow` (`api/jobs.py`, `summarize_tracks_parquet`) guarda só a média de cada trilha. Para mostrar a bola ou um jogador no quadro atual, é preciso a posição de cada quadro.
- Backend: novo endpoint (por exemplo `GET /jobs/{id}/positions`) que lê `tracks.parquet` e devolve `timestamp_s`, `track_id`, `role`, `team_id`, `x_2d`, `y_2d` por quadro. Resposta com amostragem ou paginação, para análises longas não ficarem pesadas.
- Testes: em `tests/test_api.py`, com um parquet pequeno e sintético.
- Critérios:
  - [ ] Quadros sem homografia (`x_2d` nulo) são omitidos ou marcados, não convertidos em zero.
  - [ ] Resposta tem tamanho limitado para uma análise de 15 minutos.

## R1. Bola no minimapa tático
- Motivo: a bola é o elemento que o reel B usa para mostrar a sincronia. Hoje ela é removida do minimapa, e a média de trilha não serve (a média da bola no trecho não é a posição atual).
- Depende de R0: a bola é desenhada na posição do quadro selecionado.
- Frontend: em `TacticalMinimap.tsx`, desenhar a bola com cor de destaque e tamanho maior que os jogadores. Mostrar "bola não localizada" quando o quadro não tiver bola.
- Critérios:
  - [ ] A bola aparece no minimapa quando há posição válida no quadro.
  - [ ] Quadro sem bola não quebra a tela e não desenha marcador fixo.

## R2. Vídeo e minimapa sincronizados pelo tempo
- Motivo: o reel B mostra as duas vistas com o mesmo quadro. Hoje são painéis independentes.
- Depende de R0 (posições por quadro).
- Frontend: ligar `currentTime` do `<video>` a um índice de quadro do minimapa (usando o fps do `summary.json`). Mover o slider ou o clique no minimapa deve atualizar o vídeo.
- Critérios:
  - [ ] Ao tocar o vídeo, o minimapa avança no mesmo quadro (diferença de no máximo 1 quadro).
  - [ ] Ao arrastar o vídeo, o minimapa acompanha.
  - [ ] Se o artefato não tiver fps, a sincronização é desativada com aviso, não com valor fixo.

## R3. Rastro (trajetória) dos jogadores
- Motivo: o reel B alterna entre trajetórias e mapas de calor.
- Backend: opcional. As posições já estão em `tracks.parquet`. Pode-se calcular trajetórias no frontend com janela de N segundos.
- Frontend: opção "rastro" no minimapa, com janela configurável (por exemplo, 3 s) e um jogador selecionado por vez.
- Critérios:
  - [ ] O rastro usa apenas quadros com homografia válida.
  - [ ] Trocar de jogador limpa o rastro anterior.

## R4. Alternância entre rastro e mapa de calor
- Depende de M3 (mapa de calor) em `tarefas-metricas-jogador.md`.
- Frontend: um seletor com três opções (posições, rastro, calor) no mesmo painel.
- Critérios:
  - [ ] As três visualizações usam o mesmo filtro de time e jogador.

## R5. Posse, passes e velocidade estimados na web
- Motivo: o reel B mostra esses números com a indicação de que são estimativas do trecho.
- Backend: posse já existe em `export/stats_panel.py`. Confirmar se `summary.json` expõe `possession_pct` por time. Se não expõe, incluir.
- Frontend: exibir os valores com o rótulo "estimado para este trecho" e com o método resumido em tooltip.
- Critérios:
  - [ ] A posse por time aparece na web quando o backend a fornece, e "sem dados" quando não.
  - [ ] O rótulo de estimativa fica visível junto aos números.

## R6. Explicar como a velocidade é calculada
- Motivo: no reel C, um comentário pergunta como a velocidade é calculada. A resposta é a mesma para o usuário final.
- Backend: `sports/metrics.py` estima velocidade com suavização e limite de 12,5 m/s. Documentar isso no README e na UI (texto de ajuda).
- Critérios:
  - [ ] O README traz a fórmula e o limite de descarte de outliers.
  - [ ] A UI tem um texto de ajuda curto no card físico.

## R7. Indicador de confiança da calibração de câmera
- Motivo: o reel C diz que o ponto central é o mapeamento de câmera em movimento. Hoje a homografia é aplicada sem indicar a qualidade quadro a quadro.
- Backend: expor a fração de quadros com homografia válida por segmento (já há dados em `calibration/`).
- Frontend: mostrar "cobertura de calibração: X%" ao lado do minimapa. Se for baixa, avisar que o minimapa pode estar incompleto.
- Critérios:
  - [ ] O percentual aparece no painel de dados da câmera (ver F13 em `tarefas-frontend.md`).
  - [ ] Abaixo de um limite configurável, aparece aviso.

## R8. Ajuste fino de modelo (pergunta recorrente no reel C)
- Motivo: comentários perguntam se as regras mudam ao ajustar o modelo.
- Ação: documentar em `docs/` como trocar `detection.model_path` e a lista de classes, com a regra de mapeamento para `player`, `goalkeeper`, `referee` e `ball`. O README já cita esse ponto de forma resumida.
- Critérios:
  - [ ] Existe um guia curto com o passo a passo e um exemplo de configuração.

## Decisões que ficam com o usuário
- Publicar código: os reels B e C pedem código aos comentaristas. Não há ação técnica aqui. Vale decidir se o repositório será público e se o README deve trazer isso.
- Prioridade: R1 e R2 são as que mais aproximam a web do reel B e têm custo baixo. R3 e R4 dependem de M3.
