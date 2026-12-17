import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PitchVision — Análise Tática de Futebol via YouTube",
  description:
    "Envie links do YouTube com partidas de futebol para detecção de jogadores, rastreamento da bola, separação de times e minimapa tático 2D.",
};

export const viewport: Viewport = {
  colorScheme: "light dark",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="pt-BR">
      <body>{children}</body>
    </html>
  );
}
