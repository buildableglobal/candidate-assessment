/**
 * orchestrator-excerpt.ts
 * ─────────────────────────────────────────────────────────────────────────────
 * Sanitized excerpt from the Acme AI generation pipeline.
 * This is a real slice of production code, simplified for this exercise.
 *
 * Architecture:
 *   Client → POST /generate → handleGenerateRequest()
 *                           → SSEStream (keeps HTTP connection alive)
 *                           → runPipeline() [design → quality → code]
 *                           → buildLLMRequest() → Anthropic API (streaming)
 *
 * Prompt caching:
 *   The system prompt is ~50K tokens. Anthropic caches it for 5 minutes when
 *   cache_control markers are placed correctly. A cache hit saves ~90% of input
 *   token cost for the system prefix. A cache miss incurs a 25% surcharge on
 *   top of normal input cost. Getting this wrong doubles or triples LLM spend.
 * ─────────────────────────────────────────────────────────────────────────────
 */

// ─── Constants ───────────────────────────────────────────────────────────────

const MODEL_ID = 'claude-sonnet-4-5-20250929';

// BOOT-TIME PIN: If MODEL_ID ever drifts, we fail loudly at startup rather
// than silently invalidating the cache prefix on every deploy.
// The cache_control markers below are keyed to this exact model string.
// Edit both atomically or not at all.
if (MODEL_ID !== 'claude-sonnet-4-5-20250929') {
  throw new Error(
    `[BOOT] MODEL_ID drift detected: "${MODEL_ID}". ` +
    `Cache prefix is pinned to this exact id. Update both together.`
  );
}

const ANTHROPIC_API_URL = 'https://api.anthropic.com/v1/messages';
const STALL_THRESHOLD_MS = 30_000;

// ─── Types ───────────────────────────────────────────────────────────────────

type StepKind = 'thinking' | 'editing' | 'verifying';

interface PipelineContext {
  requestId: string;
  userId: string;
  projectId: string;
  userPrompt: string;
  systemPrompt: string;
  apiKey: string;
}

interface LLMUsage {
  inputTokens: number;
  outputTokens: number;
  cacheCreationTokens: number;
  cacheReadTokens: number;
}

interface PipelineResult {
  success: boolean;
  content: string;
  usage: LLMUsage;
}

// ─── SSEStream ───────────────────────────────────────────────────────────────
// Wraps the HTTP response stream. All user-visible progress events go through
// here. The sequence number lets the client detect gaps on reconnect.

class SSEStream {
  private closed = false;
  private sseSeq = 0;
  private encoder = new TextEncoder();
  private controller: ReadableStreamDefaultController<Uint8Array> | null = null;
  private pendingChunks: Uint8Array[] = [];
  private stallTimer: ReturnType<typeof setTimeout> | null = null;
  public lastOutboundEventAt = 0;

  attachController(controller: ReadableStreamDefaultController<Uint8Array>): void {
    this.controller = controller;
    for (const chunk of this.pendingChunks) {
      this.controller.enqueue(chunk);
    }
    this.pendingChunks = [];
  }

  send(event: string, data: Record<string, unknown>): void {
    if (this.closed) return;
    try {
      this.sseSeq += 1;
      const seq = this.sseSeq;
      const payload = `id: ${seq}\nevent: ${event}\ndata: ${JSON.stringify({ ...data, _seq: seq })}\n\n`;
      const chunk = this.encoder.encode(payload);
      if (!this.controller) {
        this.pendingChunks.push(chunk);
      } else {
        this.controller.enqueue(chunk);
      }
      this.lastOutboundEventAt = Date.now();
      this.armStallWatchdog();
    } catch (e) {
      this.handleEnqueueFailure(e);
    }
  }

  sendPhaseStart(kind: StepKind, label: string): void {
    this.send('phase_start', { kind, label });
  }

  sendPhaseComplete(kind: StepKind): void {
    this.send('phase_complete', { kind });
  }

  sendNote(message: string): void {
    this.send('note', { message });
  }

  close(): void {
    this.clearStallWatchdog();
    if (this.controller && !this.closed) {
      try { this.controller.close(); } catch { /* already closed */ }
    }
    this.closed = true;
  }

  private armStallWatchdog(): void {
    if (this.closed) return;
    if (this.stallTimer) clearTimeout(this.stallTimer);
    this.stallTimer = setTimeout(() => this.fireStallNote(), STALL_THRESHOLD_MS);
  }

  private clearStallWatchdog(): void {
    if (this.stallTimer) {
      clearTimeout(this.stallTimer);
      this.stallTimer = null;
    }
  }

  private fireStallNote(): void {
    if (this.closed) return;
    this.send('note', { message: 'Still working on it…' });
  }

  private handleEnqueueFailure(e: unknown): void {
    console.warn('[SSE] enqueue failed — client likely disconnected:', e);
    this.closed = true;
  }
}

// ─── buildLLMRequest ─────────────────────────────────────────────────────────
// Constructs the Anthropic API request body with prompt-caching markers.
//
// CACHING CONTRACT:
//   cache_control must live INSIDE the structured system block and on the LAST
//   tools entry. Top-level placement is silently dropped by the API.
//   Cache TTL = 5 min. Repair iterations clustered <5min apart hit the cache.

function buildLLMRequest(
  ctx: PipelineContext,
  messages: { role: 'user' | 'assistant'; content: string }[],
  tools: Record<string, unknown>[],
): Record<string, unknown> {
  return {
    model: MODEL_ID,
    max_tokens: 64_000,
    system: [
      {
        type: 'text',
        // BUG: requestId is appended to the system prompt on every call.
        // Because cache_control covers this text block, any change to the text
        // produces a brand-new cache entry. The requestId changes every request,
        // so the cache NEVER hits — every call pays the full write surcharge.
        text: `${ctx.systemPrompt}\n\n<!-- req:${ctx.requestId} -->`,
        cache_control: { type: 'ephemeral' },
      },
    ],
    messages,
    tools: [
      ...tools,
      // Placed last so cache_control covers the entire tools array.
      { type: 'web_search_20250305', name: 'web_search', max_uses: 3, cache_control: { type: 'ephemeral' } },
    ],
    stream: true,
  };
}

// ─── callLLM ─────────────────────────────────────────────────────────────────
// Streams a single Anthropic API call, collects the response, and returns
// the content + token usage. Emits no SSE events itself — callers do that.

async function callLLM(
  requestBody: Record<string, unknown>,
  apiKey: string,
): Promise<{ content: string; usage: LLMUsage }> {
  const response = await fetch(ANTHROPIC_API_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': apiKey,
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify(requestBody),
  });

  if (!response.ok || !response.body) {
    throw new Error(`Anthropic API error: ${response.status}`);
  }

  let content = '';
  let inputTokens = 0;
  let outputTokens = 0;
  let cacheCreationTokens = 0;
  let cacheReadTokens = 0;

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (!line.startsWith('data: ')) continue;
      try {
        const event = JSON.parse(line.slice(6));

        if (event.type === 'message_start') {
          inputTokens = event.message?.usage?.input_tokens ?? 0;
          cacheCreationTokens = event.message?.usage?.cache_creation_input_tokens ?? 0;
          cacheReadTokens = event.message?.usage?.cache_read_input_tokens ?? 0;
        }

        if (event.type === 'content_block_delta' && event.delta?.type === 'text_delta') {
          content += event.delta.text;
        }

        if (event.type === 'message_delta') {
          outputTokens = event.usage?.output_tokens ?? 0;
        }
      } catch {
        // Partial JSON in stream — expected, ignore.
      }
    }
  }

  return {
    content,
    usage: { inputTokens, outputTokens, cacheCreationTokens, cacheReadTokens },
  };
}

// ─── Pipeline steps ───────────────────────────────────────────────────────────
// Each step is self-contained. Steps emit SSE events for user feedback and
// return a typed result the next step can optionally consume.

async function runDesignStep(
  ctx: PipelineContext,
  sse: SSEStream,
): Promise<{ designOutline: string; usage: LLMUsage }> {
  sse.sendPhaseStart('thinking', 'Designing your site…');

  const messages = [{ role: 'user' as const, content: ctx.userPrompt }];
  const tools: Record<string, unknown>[] = [];
  const body = buildLLMRequest(ctx, messages, tools);
  const { content, usage } = await callLLM(body, ctx.apiKey);

  sse.sendPhaseComplete('thinking');
  return { designOutline: content, usage };
}

async function runCodeStep(
  ctx: PipelineContext,
  sse: SSEStream,
  designOutline?: string,
): Promise<{ code: string; usage: LLMUsage }> {
  sse.sendPhaseStart('editing', 'Writing your code…');

  const prompt = designOutline
    ? `Design plan:\n${designOutline}\n\nNow generate the full React component.`
    : ctx.userPrompt;

  const messages = [{ role: 'user' as const, content: prompt }];
  const tools: Record<string, unknown>[] = [];
  const body = buildLLMRequest(ctx, messages, tools);
  const { content, usage } = await callLLM(body, ctx.apiKey);

  sse.sendPhaseComplete('editing');
  return { code: content, usage };
}

// ─── runPipeline ──────────────────────────────────────────────────────────────
// Orchestrates the two-step pipeline. Returns the final code output.
// Add new steps here — after design, before code.

async function runPipeline(
  ctx: PipelineContext,
  sse: SSEStream,
): Promise<PipelineResult> {
  const { designOutline, usage: designUsage } = await runDesignStep(ctx, sse);
  // ← Q2: insert runQualityCheckStep() here
  const { code, usage: codeUsage } = await runCodeStep(ctx, sse, designOutline);

  const totalUsage: LLMUsage = {
    inputTokens: designUsage.inputTokens + codeUsage.inputTokens,
    outputTokens: designUsage.outputTokens + codeUsage.outputTokens,
    cacheCreationTokens: designUsage.cacheCreationTokens + codeUsage.cacheCreationTokens,
    cacheReadTokens: designUsage.cacheReadTokens + codeUsage.cacheReadTokens,
  };

  return { success: true, content: code, usage: totalUsage };
}

// ─── recordUsage ──────────────────────────────────────────────────────────────
// Persists token counts and cost to the database for the cost dashboard.
// Called once per pipeline run after runPipeline() resolves.

function recordUsage(runId: string, usage: LLMUsage): void {
  const COST_PER_1K = {
    input: 0.003,
    output: 0.015,
    cacheWrite: 0.00375,
    cacheRead: 0.0003,
  };

  const costUsd =
    (usage.inputTokens    * COST_PER_1K.input)      / 1_000 +
    (usage.outputTokens   * COST_PER_1K.output)     / 1_000 +
    (usage.cacheCreationTokens * COST_PER_1K.cacheWrite) / 1_000 +
    (usage.cacheReadTokens     * COST_PER_1K.cacheRead)  / 1_000;

  const hitRate = usage.inputTokens + usage.cacheCreationTokens + usage.cacheReadTokens > 0
    ? usage.cacheReadTokens / (usage.inputTokens + usage.cacheCreationTokens + usage.cacheReadTokens)
    : 0;

  console.log(
    `[usage] run=${runId} in=${usage.inputTokens} out=${usage.outputTokens} ` +
    `cacheWrite=${usage.cacheCreationTokens} cacheRead=${usage.cacheReadTokens} ` +
    `hitRate=${(hitRate * 100).toFixed(1)}% cost=$${costUsd.toFixed(4)}`
  );

  // db.insert('llm_usage', { runId, ...usage, costUsd, hitRate }); // stubbed
}

// ─── handleGenerateRequest ────────────────────────────────────────────────────
// Entry point. Sets up the SSE stream and kicks off the pipeline.

export async function handleGenerateRequest(
  requestId: string,
  userId: string,
  projectId: string,
  userPrompt: string,
  systemPrompt: string,
  apiKey: string,
): Promise<ReadableStream<Uint8Array>> {
  const sse = new SSEStream();

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      sse.attachController(controller);
    },
  });

  const ctx: PipelineContext = {
    requestId,
    userId,
    projectId,
    userPrompt,
    systemPrompt,
    apiKey,
  };

  // Run pipeline async — stream stays open until pipeline finishes or errors.
  (async () => {
    try {
      const result = await runPipeline(ctx, sse);
      recordUsage(requestId, result.usage);
      sse.send('complete', { success: true, content: result.content });
    } catch (err) {
      console.error('[pipeline] error:', err);
      sse.send('error', { message: 'Generation failed. Please try again.' });
    } finally {
      sse.close();
    }
  })();

  return stream;
}
