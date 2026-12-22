# Tarefas de UX/UI — frontend PitchVision

Revisão feita sobre a tela inicial (`/`) e o histórico (`/partidas`), em 1440 px de largura,
com o app em modo de desenvolvimento e uma análise concluída (30 s, perfil rápido, sem calibração de campo válida).

## Diagnóstico

**O que já funciona bem**
- Layout em duas colunas (formulário à esquerda, resultado à direita) é claro.
- Estados de vídeo (anotado / original) e o botão de download agrupado são compreensíveis.
- A badge "API conectada" dá confiança sobre o estado do sistema.

**Problemas encontrados**
1. **Linguagem técnica para o usuário final**: "Parquet + JSON tático", "footballdetm2", "YOLO11s",
   "Homografia 2D", "tv_broadcast_cuts", "cpu", "1138.9s • cpu", "Pitch Control", "xT".
2. **Hierarquia da informação**: o título da análise é o ID técnico (`20261222-140538-085416`).
   Não há um resumo de resultado antes dos detalhes.
3. **Alertas com tom de erro**: avisos informativos de câmera aparecem em caixa vermelha e
   com texto longo, como se a análise tivesse falhado.
4. **Cartões de indicadores quebrando mal**: "~7 por quadro", "+0.338 / +0.000", "75.2% / 24.8%"
   quebram em duas ou três linhas e misturam unidades.
5. **Dados implausíveis exibidos**: "Área do bloco 8107554 m²" e "Largura 261.8 m" em campo de
   105 × 68 m. Causa: o cálculo usa máximo e mínimo de todas as posições, sem descartar pontos
   fora do campo (ver `sports/metrics.py`, bloco de forma).
6. **Tabela de carga física com 100+ linhas**: sem paginação, sem ordenação, sem busca; a
   última coluna ("Alta intensidade") é cortada na horizontal.
7. **Página longa e sem navegação**: o resultado tem ~15 seções empilhadas. Os downloads ficam no
   meio da página.
8. **Formulário denso**: todas as opções (perfil, aceleração, minimapa) aparecem de uma vez,
   com termos técnicos ("Aceleração de hardware", "Perfil de detecção").
9. **Histórico de análises embaixo do formulário**: a lista de análises anteriores some em
   páginas longas; não há um lugar claro para trocar de análise.
10. **Indicador de desenvolvimento visível** ("108 Issues" do Next.js) no canto inferior esquerdo.
    Só aparece em `next dev`, mas polui as capturas.
11. **Rótulos ambíguos**: "Pitch Control 75.2% / 24.8%" com "Disputado: 0.0%" não explica o que
    é cada número; "Time 1 (estimativa de posse)" sem legenda.
12. **Legenda do vídeo ausente**: "Seg 0 | 2D: ON" e os rótulos "T1 #6" não têm explicação.
13. **Página de partidas vazia e sem orientação**: "Nenhuma partida cadastrada ainda." não
    explica o que é cadastrar nem como.
14. **Responsividade não verificada** em telas estreitas (≤ 900 px e celular).

## Tarefas (ordem de prioridade)

| ID | Tarefa | Prioridade | Branch |
|----|--------|-----------|--------|
| U1 | Corrigir cálculo de largura/comprimento/área do time (descartar pontos fora do campo) | Alta (bug) | fix/ux-u1-forma-time |
| U2 | Alertas informativos em tom de aviso (âmbar), não de erro; texto curto com "saiba mais" | Alta | feat/ux-u2-alertas |
| U3 | Título da análise legível (nome do arquivo/data + trecho); ID em texto secundário | Alta | feat/ux-u3-titulo-analise |
| U4 | Cartões de indicadores: tamanho fixo, sem quebra feia, unidade ao lado do número | Alta | feat/ux-u4-cartoes |
| U5 | Linguagem para o usuário: rótulos em português claro e tooltips com a definição técnica | Alta | feat/ux-u5-linguagem |
| U6 | Tabelas longas: paginação de 10 linhas, ordenação por coluna e busca por jogador | Alta | feat/ux-u6-tabelas |
| U7 | Navegação por abas no resultado (Resumo, Tática, Físico, Eventos, Técnico, Arquivos) | Média | feat/ux-u7-abas-resultado |
| U8 | Formulário: opções avançadas recolhidas; padrões sensatos; ajuda contextual | Média | feat/ux-u8-formulario |
| U9 | Histórico de análises como lista lateral sempre visível, com troca rápida | Média | feat/ux-u9-historico-lateral |
| U10 | Ocultar o indicador de desenvolvimento do Next.js | Baixa | feat/ux-u10-dev-indicator |
| U11 | Legenda do vídeo (cores, rótulos T1/T2, "2D: ON") | Média | feat/ux-u11-legenda-video |
| U12 | Estado vazio e orientação na página de partidas | Baixa | feat/ux-u12-partidas-vazio |
| U13 | Responsividade verificada para telas ≤ 900 px e celular | Média | feat/ux-u13-responsivo |
| U14 | Acessibilidade: contraste do texto secundário, foco visível, rótulos de ícones | Média | feat/ux-u14-acessibilidade |

## Critérios gerais
- Cada tarefa tem uma branch própria, a partir da `main`.
- Validação: `npx tsc --noEmit`, `npm run lint` e captura de tela antes/depois.
- Nenhuma mudança de comportamento do backend, exceto U1 (correção de cálculo).
