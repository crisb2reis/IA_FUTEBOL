"use client";

import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { createJob, extractYouTubeId, uploadJob } from "@/lib/api";
import type { JobRecord, PresetName } from "@/lib/types";
import styles from "./AnalysisForm.module.css";

interface AnalysisFormProps {
  onJobCreated: (job: JobRecord) => void;
}

const YOUTUBE_URL_PATTERN =
  "https?://(www\\.|m\\.|music\\.)?(youtube\\.com|youtu\\.be|youtube-nocookie\\.com)/.+";
const START_TIME_PATTERN = "^(\\d+(?:\\.\\d+)?|\\d{1,2}:\\d{2}(?::\\d{2}(?:\\.\\d+)?)?)$";
const DURATION_PATTERN = "^([3-9]|[1-9][0-9]|1[01][0-9]|120)$";

const MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024;

export function AnalysisForm({ onJobCreated }: AnalysisFormProps) {
  const formRef = useRef<HTMLFormElement>(null);
  const urlRef = useRef<HTMLInputElement>(null);
  const startRef = useRef<HTMLInputElement>(null);
  const durationRef = useRef<HTMLInputElement>(null);
  const announcerRef = useRef<HTMLDivElement>(null);
  const announceTimerRef = useRef<number | null>(null);
  const announcedFieldRef = useRef<HTMLElement | null>(null);

  const headingId = useId();
  const radioPrefix = useId();
  const urlId = useId();
  const urlHintId = useId();
  const urlErrorId = useId();
  const startId = useId();
  const startHintId = useId();
  const startErrorId = useId();
  const durationId = useId();
  const durationHintId = useId();
  const durationErrorId = useId();
  const renderVideoId = useId();
  const sourceLegendId = useId();
  const fileId = useId();
  const fileHintId = useId();
  const fileErrorId = useId();

  const [invalidFields, setInvalidFields] = useState<Record<string, boolean>>({});

  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [startTime, setStartTime] = useState("00:00:30");
  const [durationStr, setDurationStr] = useState("15");
  const [preset, setPreset] = useState<PresetName>("default");
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda">("auto");
  const [renderVideo, setRenderVideo] = useState(true);
  const [sourceMode, setSourceMode] = useState<"youtube" | "file">("youtube");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);

  const [urlError, setUrlError] = useState(
    "Informe um link válido do YouTube (ex: https://www.youtube.com/watch?v=...).",
  );
  const [startError, setStartError] = useState(
    "Use formato HH:MM:SS, MM:SS ou segundos (ex: 00:01:30).",
  );
  const [durationError, setDurationError] = useState(
    "Informe um número inteiro de 3 a 120 segundos.",
  );

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [submitSuccess, setSubmitSuccess] = useState<string | null>(null);

  const previewVideoId = extractYouTubeId(youtubeUrl);

  useEffect(() => {
    const form = formRef.current;
    if (!form) return;

    const dirtyState = new WeakMap<
      Element,
      { hasInteracted: boolean; hasBlurred: boolean }
    >();
    const announced = new WeakSet<Element>();
    const supportsUserInvalid =
      typeof CSS !== "undefined" && CSS.supports("selector(:user-invalid)");

    const controls = form.querySelectorAll<
      HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement
    >("input, select, textarea");

    controls.forEach((el) => {
      if (!el.hasAttribute("aria-invalid")) {
        el.setAttribute("aria-invalid", "false");
      }
    });

    const linkError = (el: HTMLElement, shown: boolean) => {
      const errorId = el.dataset.error;
      if (!errorId) return;
      const ids = (el.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter((id) => id && id !== errorId);
      if (shown) ids.push(errorId);
      if (ids.length) {
        el.setAttribute("aria-describedby", ids.join(" "));
      } else {
        el.removeAttribute("aria-describedby");
      }
    };

    const announceError = (el: HTMLInputElement) => {
      const errorId = el.dataset.error;
      if (!errorId || !announcerRef.current) return;
      const errorEl = document.getElementById(errorId);
      if (!errorEl) return;
      const labelText = el.labels?.[0]?.textContent?.replace("*", "").trim() ?? "";
      const errorText = errorEl.textContent?.trim() ?? "";
      if (announceTimerRef.current !== null) {
        window.clearTimeout(announceTimerRef.current);
      }
      announcerRef.current.textContent = "";
      announcedFieldRef.current = el;
      announceTimerRef.current = window.setTimeout(() => {
        if (announcerRef.current) {
          announcerRef.current.textContent = labelText
            ? `${labelText}: ${errorText}`
            : errorText;
        }
      }, 500);
    };

    const syncControl = (el: EventTarget | null, shouldAnnounce = false) => {
      if (!(el instanceof HTMLInputElement)) return;
      const invalid = supportsUserInvalid
        ? el.matches(":user-invalid")
        : !el.validity.valid && Boolean(dirtyState.get(el)?.hasBlurred);

      if (!supportsUserInvalid && dirtyState.get(el)?.hasBlurred) {
        el.classList.toggle("user-invalid-fallback", !el.validity.valid);
        el.classList.toggle("user-valid-fallback", el.validity.valid);
      }

      if (invalid) {
        if (shouldAnnounce && !announced.has(el)) {
          announceError(el);
          announced.add(el);
        }
        el.setAttribute("aria-invalid", "true");
        linkError(el, true);
        if (el.name) {
          setInvalidFields((prev) => (prev[el.name] ? prev : { ...prev, [el.name]: true }));
        }
      } else {
        el.setAttribute("aria-invalid", "false");
        linkError(el, false);
        announced.delete(el);
        if (el.name) {
          setInvalidFields((prev) => (prev[el.name] ? { ...prev, [el.name]: false } : prev));
        }
        if (announcedFieldRef.current === el) {
          if (announceTimerRef.current !== null) {
            window.clearTimeout(announceTimerRef.current);
          }
          if (announcerRef.current) announcerRef.current.textContent = "";
        }
      }
    };

    const onBlur = (e: FocusEvent) => {
      const target = e.target;
      if (target instanceof HTMLInputElement) {
        const st = dirtyState.get(target) ?? { hasInteracted: false, hasBlurred: false };
        st.hasBlurred = true;
        dirtyState.set(target, st);
      }
      syncControl(target, true);
    };

    const onInput = (e: Event) => {
      const target = e.target;
      if (target instanceof HTMLInputElement) {
        const st = dirtyState.get(target) ?? { hasInteracted: false, hasBlurred: false };
        st.hasInteracted = true;
        dirtyState.set(target, st);
        if (target.hasAttribute("aria-invalid")) {
          syncControl(target, false);
        }
      }
    };

    const onInvalid = (e: Event) => {
      const target = e.target;
      if (target instanceof HTMLInputElement) {
        dirtyState.set(target, { hasInteracted: true, hasBlurred: true });
        announced.add(target);
        syncControl(target, false);
      }
    };

    form.addEventListener("blur", onBlur, true);
    form.addEventListener("input", onInput);
    form.addEventListener("invalid", onInvalid, true);

    return () => {
      form.removeEventListener("blur", onBlur, true);
      form.removeEventListener("input", onInput);
      form.removeEventListener("invalid", onInvalid, true);
      if (announceTimerRef.current !== null) {
        window.clearTimeout(announceTimerRef.current);
      }
    };
  }, []);

  const validateUrlCustom = (value: string) => {
    const input = urlRef.current;
    if (!input) return;
    if (!value.trim()) {
      input.setCustomValidity("");
      setUrlError("Informe o link do vídeo do YouTube.");
      return;
    }
    if (!extractYouTubeId(value)) {
      const msg =
        "Não foi possível identificar um ID de vídeo válido do YouTube neste link.";
      input.setCustomValidity(msg);
      setUrlError(msg);
      return;
    }
    input.setCustomValidity("");
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setIsSubmitting(false);
    setServerError(null);
    setSubmitSuccess(null);
    setInvalidFields({});

    if (sourceMode === "youtube") validateUrlCustom(youtubeUrl);
    if (sourceMode === "file" && !selectedFile) {
      setFileError("Escolha um arquivo de vídeo.");
      return;
    }
    const form = formRef.current;
    if (!form) return;

    if (!form.checkValidity()) {
      const firstInvalid = form.querySelector<HTMLElement>(":invalid");
      firstInvalid?.focus();
      form.reportValidity();
      return;
    }

    const parsedDuration = Number.parseInt(durationStr.trim(), 10);
    if (Number.isNaN(parsedDuration) || parsedDuration < 3 || parsedDuration > 120) {
      durationRef.current?.setCustomValidity("Informe entre 3 e 120 segundos.");
      setDurationError("Informe entre 3 e 120 segundos.");
      durationRef.current?.focus();
      return;
    }

    setIsSubmitting(true);
    try {
      const options = {
        start_time: startTime.trim(),
        duration_s: parsedDuration,
        preset,
        device,
        render_video: renderVideo,
      };
      const job =
        sourceMode === "file" && selectedFile
          ? await uploadJob(selectedFile, options)
          : await createJob({ youtube_url: youtubeUrl.trim(), ...options });
      setSubmitSuccess(`Análise ${job.id} enviada para processamento.`);
      onJobCreated(job);
    } catch (err) {
      setServerError(
        err instanceof Error ? err.message : "Falha ao enviar análise para o servidor.",
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleReset = () => {
    setYoutubeUrl("");
    setSelectedFile(null);
    setFileError(null);
    setStartTime("00:00:30");
    setDurationStr("15");
    setPreset("default");
    setDevice("auto");
    setRenderVideo(true);
    setIsSubmitting(false);
    setServerError(null);
    setSubmitSuccess(null);
    setInvalidFields({});

    const form = formRef.current;
    if (form) {
      form.reset();
      form.querySelectorAll<HTMLInputElement>("input").forEach((el) => {
        el.setCustomValidity("");
        el.classList.remove("user-invalid-fallback", "user-valid-fallback");
        el.setAttribute("aria-invalid", "false");
      });
    }
  };

  return (
    <section className={styles.card} aria-labelledby={headingId}>
      <h2 id={headingId} className={styles.heading}>
        Nova análise de vídeo do YouTube
      </h2>
      <p className={styles.lead}>
        Cole o link da partida ou dos melhores momentos e escolha o trecho que a IA deve
        processar.
      </p>

      <div ref={announcerRef} aria-live="polite" className="visually-hidden" />

      <form ref={formRef} onSubmit={handleSubmit} aria-labelledby={headingId}>
        <fieldset className={styles.fieldset}>
          <legend id={sourceLegendId} className={styles.legend}>
            Origem do vídeo
          </legend>
          <div className={styles.radioList}>
            <div className={styles.radioRow}>
              <input
                type="radio"
                id={`${radioPrefix}-source-youtube`}
                name="source"
                value="youtube"
                className={styles.radioInput}
                checked={sourceMode === "youtube"}
                onChange={() => setSourceMode("youtube")}
              />
              <label htmlFor={`${radioPrefix}-source-youtube`} className={styles.radioLabel}>
                <strong>Link do YouTube</strong>
              </label>
            </div>
            <div className={styles.radioRow}>
              <input
                type="radio"
                id={`${radioPrefix}-source-file`}
                name="source"
                value="file"
                className={styles.radioInput}
                checked={sourceMode === "file"}
                onChange={() => setSourceMode("file")}
              />
              <label htmlFor={`${radioPrefix}-source-file`} className={styles.radioLabel}>
                <strong>Arquivo do computador</strong>
              </label>
            </div>
          </div>
        </fieldset>

        {sourceMode === "file" ? (
          <div className={styles.formGroup}>
            <label htmlFor={fileId} className={styles.label}>
              Arquivo de vídeo{" "}
              <span className={styles.requiredMark} aria-hidden="true">
                *
              </span>
            </label>
            <span id={fileHintId} className={styles.hint}>
              MP4, MOV, MKV, AVI ou WEBM, até 2 GB. Envie apenas vídeos que você tem direito de analisar.
            </span>
            <input
              id={fileId}
              type="file"
              accept="video/*,.mp4,.mov,.mkv,.avi,.webm"
              className={styles.input}
              aria-describedby={fileHintId}
              aria-invalid={fileError ? "true" : "false"}
              onChange={(e) => {
                const file = e.target.files?.[0] ?? null;
                setSelectedFile(file);
                if (!file) setFileError("Escolha um arquivo de vídeo.");
                else if (file.size > MAX_UPLOAD_BYTES) setFileError("O arquivo passa do limite de 2 GB.");
                else setFileError(null);
              }}
            />
            {selectedFile && !fileError ? (
              <span className={styles.hint}>
                {selectedFile.name} ({(selectedFile.size / 1_000_000).toFixed(0)} MB)
              </span>
            ) : null}
            {fileError ? (
              <div id={fileErrorId} className={styles.errorMsg}>
                <span role="img" aria-label="Erro">
                  ❌
                </span>{" "}
                {fileError}
              </div>
            ) : null}
          </div>
        ) : null}

        {sourceMode === "youtube" ? (
        <div className={styles.formGroup}>
          <label htmlFor={urlId} className={styles.label}>
            Link do YouTube{" "}
            <span className={styles.requiredMark} aria-hidden="true">
              *
            </span>
          </label>
          <span id={urlHintId} className={styles.hint}>
            Aceita youtube.com/watch?v=..., youtu.be/... ou youtube.com/shorts/...
          </span>
          <input
            ref={urlRef}
            id={urlId}
            name="youtube_url"
            type="url"
            className={styles.input}
            required
            pattern={YOUTUBE_URL_PATTERN}
            autoComplete="url"
            autoCorrect="off"
            autoCapitalize="none"
            spellCheck={false}
            inputMode="url"
            enterKeyHint="next"
            placeholder="https://www.youtube.com/watch?v=..."
            value={youtubeUrl}
            onChange={(e) => {
              const val = e.target.value;
              setYoutubeUrl(val);
              validateUrlCustom(val);
            }}
            onBlur={(e) => validateUrlCustom(e.target.value)}
            aria-invalid={invalidFields.youtube_url ? "true" : "false"}
            aria-describedby={invalidFields.youtube_url ? `${urlHintId} ${urlErrorId}` : urlHintId}
            data-error={urlErrorId}
          />
          <div id={urlErrorId} className={styles.errorMsg}>
            <span role="img" aria-label="Erro">
              ❌
            </span>{" "}
            {urlError}
          </div>
        </div>
        ) : null}

        {sourceMode === "youtube" && previewVideoId ? (
          <div className={styles.previewBox}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={`https://i.ytimg.com/vi/${previewVideoId}/hqdefault.jpg`}
              alt={`Miniatura do vídeo ${previewVideoId} do YouTube`}
              className={styles.previewThumb}
            />
            <div className={styles.previewMeta}>
              <div className={styles.previewTitle}>Vídeo do YouTube detectado</div>
              <div className={styles.previewSub}>ID: {previewVideoId}</div>
            </div>
          </div>
        ) : null}

        <div className={styles.splitRow}>
          <div className={styles.formGroup}>
            <label htmlFor={startId} className={styles.label}>
              Início do trecho{" "}
              <span className={styles.requiredMark} aria-hidden="true">
                *
              </span>
            </label>
            <span id={startHintId} className={styles.hint}>
              Formato HH:MM:SS, MM:SS ou segundos.
            </span>
            <input
              ref={startRef}
              id={startId}
              name="start_time"
              type="text"
              className={styles.input}
              required
              pattern={START_TIME_PATTERN}
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              enterKeyHint="next"
              value={startTime}
              onChange={(e) => {
                setStartTime(e.target.value);
                e.target.setCustomValidity("");
              }}
              onInvalid={() =>
                setStartError("Use formato HH:MM:SS, MM:SS ou segundos (ex: 00:01:30).")
              }
              aria-invalid={invalidFields.start_time ? "true" : "false"}
              aria-describedby={
                invalidFields.start_time ? `${startHintId} ${startErrorId}` : startHintId
              }
              data-error={startErrorId}
            />
            <div id={startErrorId} className={styles.errorMsg}>
              <span role="img" aria-label="Erro">
                ❌
              </span>{" "}
              {startError}
            </div>
            <div className={styles.quickRow} aria-label="Atalhos de tempo inicial">
              {["00:00:00", "00:00:30", "00:01:00", "00:05:00"].map((ts) => (
                <button
                  key={ts}
                  type="button"
                  className={styles.chipButton}
                  onClick={() => {
                    setStartTime(ts);
                    startRef.current?.setCustomValidity("");
                  }}
                >
                  {ts}
                </button>
              ))}
            </div>
          </div>

          <div className={styles.formGroup}>
            <label htmlFor={durationId} className={styles.label}>
              Duração (segundos){" "}
              <span className={styles.requiredMark} aria-hidden="true">
                *
              </span>
            </label>
            <span id={durationHintId} className={styles.hint}>
              Entre 3 e 120 segundos por análise.
            </span>
            <input
              ref={durationRef}
              id={durationId}
              name="duration_s"
              type="text"
              className={styles.input}
              required
              pattern={DURATION_PATTERN}
              inputMode="numeric"
              enterKeyHint="done"
              value={durationStr}
              onChange={(e) => {
                setDurationStr(e.target.value);
                e.target.setCustomValidity("");
              }}
              onInvalid={() =>
                setDurationError("Informe um número inteiro de 3 a 120 segundos.")
              }
              aria-invalid={invalidFields.duration_s ? "true" : "false"}
              aria-describedby={
                invalidFields.duration_s ? `${durationHintId} ${durationErrorId}` : durationHintId
              }
              data-error={durationErrorId}
            />
            <div id={durationErrorId} className={styles.errorMsg}>
              <span role="img" aria-label="Erro">
                ❌
              </span>{" "}
              {durationError}
            </div>
            <div className={styles.quickRow} aria-label="Atalhos de duração">
              {["10", "15", "30", "45"].map((sec) => (
                <button
                  key={sec}
                  type="button"
                  className={styles.chipButton}
                  onClick={() => {
                    setDurationStr(sec);
                    durationRef.current?.setCustomValidity("");
                  }}
                >
                  {sec}s
                </button>
              ))}
            </div>
          </div>
        </div>

        <fieldset className={styles.fieldset}>
          <legend className={styles.legend}>Qualidade da análise</legend>
          <div className={styles.radioList}>
            <div className={styles.radioRow}>
              <input
                type="radio"
                id={`${radioPrefix}-preset-default`}
                name="preset"
                value="default"
                className={styles.radioInput}
                checked={preset === "default"}
                onChange={() => setPreset("default")}
              />
              <label htmlFor={`${radioPrefix}-preset-default`} className={styles.radioLabel}>
                <strong>Rápida</strong>
                <span className={styles.radioDesc}>
                  Ideal para testes e vídeos em boa resolução. Processa mais rápido.
                </span>
              </label>
            </div>
            <div className={styles.radioRow}>
              <input
                type="radio"
                id={`${radioPrefix}-preset-high-recall`}
                name="preset"
                value="high_recall"
                className={styles.radioInput}
                checked={preset === "high_recall"}
                onChange={() => setPreset("high_recall")}
              />
              <label htmlFor={`${radioPrefix}-preset-high-recall`} className={styles.radioLabel}>
                <strong>Alta precisão</strong>
                <span className={styles.radioDesc}>
                  Mais lenta. Melhor para jogadores distantes e bola pequena.
                </span>
              </label>
            </div>
          </div>
        </fieldset>

        <details className={styles.advanced}>
        <summary className={styles.advancedSummary}>Opções avançadas</summary>
        <fieldset className={styles.fieldset}>
          <legend className={styles.legend}>Processamento</legend>
          <div className={styles.radioList}>
            {(
              [
                ["auto", "Automático (recomendado)", "Usa a placa NVIDIA se houver; senão, o processador."],
                ["cpu", "Processador", "Usa apenas o processador. Mais lento."],
                ["cuda", "Placa NVIDIA (CUDA)", "Exige uma placa NVIDIA com CUDA instalada."],
              ] as const
            ).map(([val, title, desc]) => (
              <div key={val} className={styles.radioRow}>
                <input
                  type="radio"
                  id={`${radioPrefix}-device-${val}`}
                  name="device"
                  value={val}
                  className={styles.radioInput}
                  checked={device === val}
                  onChange={() => setDevice(val)}
                />
                <label htmlFor={`${radioPrefix}-device-${val}`} className={styles.radioLabel}>
                  <strong>{title}</strong>
                  <span className={styles.radioDesc}>{desc}</span>
                </label>
              </div>
            ))}
          </div>
        </fieldset>

        <div className={styles.checkboxRow}>
          <input
            type="checkbox"
            id={renderVideoId}
            name="render_video"
            className={styles.checkboxInput}
            checked={renderVideo}
            onChange={(e) => setRenderVideo(e.target.checked)}
          />
          <label htmlFor={renderVideoId} className={styles.checkboxLabel}>
            Gerar vídeo com marcações e minimapa
            <span className={styles.radioDesc}>
              Leva mais tempo. Desmarque para obter apenas os números e os relatórios.
            </span>
          </label>
        </div>
        </details>

        <div className={styles.actions}>
          <button type="submit" className={styles.submitBtn} disabled={isSubmitting}>
            {isSubmitting
              ? "Enviando análise..."
              : sourceMode === "file"
                ? "Enviar e analisar vídeo"
                : "Analisar vídeo do YouTube"}
          </button>
          <button type="button" className={styles.secondaryBtn} onClick={handleReset}>
            Limpar
          </button>
        </div>

        <div role="status" aria-live="polite">
          {serverError ? (
            <div className={`${styles.submitBanner} ${styles.bannerError}`}>
              <span role="img" aria-label="Erro">
                ❌
              </span>{" "}
              {serverError}
            </div>
          ) : null}
          {submitSuccess ? (
            <div className={`${styles.submitBanner} ${styles.bannerSuccess}`}>
              <span role="img" aria-label="Sucesso">
                ✅
              </span>{" "}
              {submitSuccess}
            </div>
          ) : null}
        </div>
      </form>
    </section>
  );
}
