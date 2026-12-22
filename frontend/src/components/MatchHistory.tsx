"use client";

import Link from "next/link";
import { useCallback, useEffect, useState, type FormEvent } from "react";
import { getMatch, listMatches, registerMatch, reprocessMatch } from "@/lib/api";
import type { MatchRecord, RegisterMatchPayload } from "@/lib/types";
import styles from "./MatchHistory.module.css";

const EMPTY_FORM: RegisterMatchPayload = { match_id: "", name: "", source: "" };

function formatDate(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("pt-BR");
}

export function MatchHistory() {
  const [matches, setMatches] = useState<MatchRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selected, setSelected] = useState<MatchRecord | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [form, setForm] = useState<RegisterMatchPayload>(EMPTY_FORM);
  const [showForm, setShowForm] = useState(false);

  // Same pattern as the home page: the request runs inside the effect and state is set after it resolves.
  const [reloadToken, setReloadToken] = useState(0);
  const refreshList = useCallback(() => setReloadToken((t) => t + 1), []);

  useEffect(() => {
    let active = true;
    listMatches()
      .then((fetched) => {
        if (!active) return;
        setMatches(fetched);
        setLoadError(null);
      })
      .catch((err: unknown) => {
        if (active) setLoadError(err instanceof Error ? err.message : "Erro ao carregar partidas.");
      });
    return () => {
      active = false;
    };
  }, [reloadToken]);

  const loadDetail = useCallback(async (matchId: string) => {
    try {
      setSelected(await getMatch(matchId));
    } catch (err) {
      setSelected(null);
      setActionError(err instanceof Error ? err.message : "Erro ao carregar a partida.");
    }
  }, []);

  const handleSelect = (matchId: string) => {
    setActionError(null);
    setActionMessage(null);
    setSelectedId(matchId);
    void loadDetail(matchId);
  };

  const handleRegister = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setBusy(true);
    setActionError(null);
    setActionMessage(null);
    try {
      const rec = await registerMatch({
        match_id: form.match_id.trim(),
        name: form.name.trim(),
        source: form.source.trim(),
      });
      setActionMessage(`Partida "${rec.name}" cadastrada.`);
      setForm(EMPTY_FORM);
      setShowForm(false);
      await refreshList();
      setSelectedId(rec.match_id);
      setSelected(rec);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Erro ao cadastrar a partida.");
    } finally {
      setBusy(false);
    }
  };

  const handleReprocess = async () => {
    if (!selected) return;
    setBusy(true);
    setActionError(null);
    setActionMessage(null);
    try {
      await reprocessMatch(selected.match_id);
      setActionMessage("Reprocessamento concluído.");
      await refreshList();
      await loadDetail(selected.match_id);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Erro ao reprocessar a partida.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className={styles.layout}>
      <section className={styles.card} aria-labelledby="matches-heading">
        <div className={styles.header}>
          <h2 id="matches-heading" className={styles.heading}>
            Partidas
          </h2>
          <button
            type="button"
            className={styles.button}
            onClick={() => setShowForm((v) => !v)}
            aria-expanded={showForm}
          >
            {showForm ? "Cancelar" : "Cadastrar partida"}
          </button>
        </div>

        {showForm ? (
          <form className={styles.form} onSubmit={handleRegister}>
            <label className={styles.field}>
              <span>Identificador</span>
              <input
                required
                maxLength={120}
                value={form.match_id}
                onChange={(e) => setForm({ ...form, match_id: e.target.value })}
                placeholder="ex: brasileirao-2026-r12"
              />
            </label>
            <label className={styles.field}>
              <span>Nome</span>
              <input
                required
                maxLength={200}
                value={form.name}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                placeholder="ex: Time A x Time B"
              />
            </label>
            <label className={styles.field}>
              <span>Origem (URL ou caminho)</span>
              <input
                required
                maxLength={500}
                value={form.source}
                onChange={(e) => setForm({ ...form, source: e.target.value })}
              />
            </label>
            <button type="submit" className={styles.button} disabled={busy}>
              {busy ? "Salvando..." : "Salvar"}
            </button>
          </form>
        ) : null}

        {loadError ? (
          <div className={styles.errorBox} role="alert">
            {loadError}
          </div>
        ) : null}

        {matches.length === 0 && !loadError ? (
          <div className={styles.emptyState}>
            <p className={styles.emptyTitle}>Nenhuma partida cadastrada ainda</p>
            <p className={styles.empty}>
              Partidas aparecem aqui depois de analisadas. Envie um vídeo na página inicial para
              começar, ou cadastre uma partida manualmente se já tiver os dados.
            </p>
            <Link href="/" className={styles.emptyLink}>
              Analisar um vídeo
            </Link>
          </div>
        ) : (
          <ul className={styles.list} aria-label="Lista de partidas">
            {matches.map((m) => (
              <li key={m.match_id}>
                <button
                  type="button"
                  className={`${styles.item} ${m.match_id === selectedId ? styles.itemActive : ""}`}
                  onClick={() => handleSelect(m.match_id)}
                  aria-current={m.match_id === selectedId ? "true" : undefined}
                >
                  <span className={styles.itemName}>{m.name}</span>
                  <span className={styles.itemMeta}>
                    {formatDate(m.created_at)} • {m.status}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className={styles.card} aria-labelledby="match-detail-heading">
        <h2 id="match-detail-heading" className={styles.heading}>
          Detalhes
        </h2>

        {actionMessage ? (
          <div className={styles.okBox} role="status">
            {actionMessage}
          </div>
        ) : null}
        {actionError ? (
          <div className={styles.errorBox} role="alert">
            {actionError}
          </div>
        ) : null}

        {!selected ? (
          <p className={styles.empty}>Selecione uma partida para ver os detalhes.</p>
        ) : (
          <>
            <dl className={styles.details}>
              <dt>Identificador</dt>
              <dd>{selected.match_id}</dd>
              <dt>Nome</dt>
              <dd>{selected.name}</dd>
              <dt>Origem</dt>
              <dd className={styles.wrap}>{selected.source}</dd>
              <dt>Status</dt>
              <dd>{selected.status}</dd>
              <dt>Criada em</dt>
              <dd>{formatDate(selected.created_at)}</dd>
              <dt>Atualizada em</dt>
              <dd>{formatDate(selected.updated_at)}</dd>
              <dt>Versão da configuração</dt>
              <dd>{selected.config_version}</dd>
            </dl>

            <h3 className={styles.subheading}>Artefatos</h3>
            {Object.keys(selected.artifacts).length === 0 ? (
              <p className={styles.empty}>Nenhum artefato registrado.</p>
            ) : (
              <ul className={styles.artifacts}>
                {Object.entries(selected.artifacts).map(([key, value]) => (
                  <li key={key}>
                    <strong>{key}:</strong> <span className={styles.wrap}>{value}</span>
                  </li>
                ))}
              </ul>
            )}

            <div className={styles.actions}>
              <button type="button" className={styles.button} onClick={handleReprocess} disabled={busy}>
                {busy ? "Reprocessando..." : "Reprocessar a partir do tracks.parquet"}
              </button>
              <span className={styles.hint}>
                Usa os tracks já salvos e não baixa nem reprocessa o vídeo.
              </span>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
