# Tarefas: métricas de jogador e de time (pedido de 2026-12-21)

Pedido original: distância total, velocidade em km/h, distância acima de 25 km/h,
mapa de calor, passes certos/errados, finalizações certas/erradas e número de desarmes.

Cada tarefa tem uma branch própria, empilhada na anterior (M1 sobre main, M2 sobre M1, ...).

| ID | Tarefa | Situação antes | Branch |
|----|--------|----------------|--------|
| M1 | Velocidade em km/h (card e tabela por jogador) | Backend em m/s; frontend só m/s | feat/m1-velocidade-kmh |
| M2 | Distância acima de 25 km/h (total e por jogador) | Backend tem `sprint_distance_m`; frontend não mostra | feat/m2-distancia-sprint |
| M3 | Mapa de calor por time e por jogador | Não existe | feat/m3-mapa-calor |
| M4 | Passes certos/errados por time e percentual de acerto | Backend tem `pass` e `pass_incomplete`, sem resumo por time | feat/m4-passes-certos-errados |
| M5 | Número de desarmes por time | Não existe; `recovery` já é a bola recuperada de um adversário | feat/m5-desarmes |

Finalizações certas/erradas já existem (`shots` no backend, painel de ataque no frontend): sem tarefa.
Distância total já existe (backend e frontend): sem tarefa.

## M1 — Velocidade em km/h
- Backend: nenhuma mudança obrigatória; a conversão é `km/h = m/s × 3,6`.
- Frontend: helper `lib/physical.ts` (`mpsToKmh`, `formatKmh`).
- Mostrar pico em km/h no card "Físico (estimado)" e na tabela de jogadores.
- Critério: velocidade pico de 7,0 m/s aparece como 25,2 km/h.

## M2 — Distância acima de 25 km/h
- Backend: `sprint_threshold_mps` = 7,0 m/s, que equivale a 25,2 km/h. Mantido para não alterar
  `sprint_count` de análises existentes. A UI mostra o limite real (25,2 km/h).
- Frontend: coluna "Dist. > 25 km/h" por jogador e total do time no card físico.
- Critério: soma dos jogadores do time = total do time.

## M3 — Mapa de calor
- Backend: `sports/heatmap.py` com `compute_heatmap(records)`: grade 21×14 (células de 5 m) sobre
  105×68 m, contagem de quadros por célula, por time e por jogador. Usa apenas quadros com
  homografia válida. Vai em `analytics.heatmap` no `compute_sports_analytics`.
- Sem homografia válida: `status: "sem dados"`, sem grade.
- Frontend: `lib/heatmap.ts` (normalização, seleção de time/jogador) e `HeatmapPanel.tsx` (SVG do campo).

## M4 — Passes certos/errados
- Backend: `events/analytics.py` `compute_pass_summary(events)` → por time: `completed`
  (`pass`), `incomplete` (`pass_incomplete`), `total`, `accuracy_pct` (None sem passes).
  Vai em `events.pass_summary`.
- Frontend: `PassSummary.tsx` dentro do cartão de eventos, com percentual de acerto.

## M5 — Desarmes
- Definição: `recovery` é a recuperação da bola de um adversário, detectada pela mudança de
  posse entre times. Desarme = `recovery` do time. Não distingue desarme de interceptação
  ou bola solta; a UI deve dizer isso ("Desarmes / recuperações").
- Backend: `events.defensive_summary` com `desarmes` por time (contagem de `recovery`).
- Frontend: linha de desarmes no `PassSummary` (ou bloco ao lado).
