// src/aiGateway.js
// AI Gateway — supports Groq (free) and OpenAI.
// Groq uses the same openai SDK — just a different baseURL and model name.
// All DPR error cases handled: 3s timeout, 5s stream-cut, 429 backoff, 401 surface.
'use strict';

const FIRST_TOKEN_TIMEOUT_MS = 3_000;
const MID_STREAM_TIMEOUT_MS  = 5_000;
const MAX_TOKENS              = 800;
const RATE_LIMIT_BACKOFF_MS   = 10_000;

// ── Provider config ───────────────────────────────────────────────────────────
const PROVIDERS = {
  groq: {
    name:    'Groq',
    baseURL: 'https://api.groq.com/openai/v1',
    model:   'llama-3.3-70b-versatile',
  },
  openai: {
    name:    'OpenAI',
    baseURL: 'https://api.openai.com/v1',
    model:   'gpt-4o',
  },
};

function getProviderCfg(apiKey) {
  if (apiKey && apiKey.startsWith('sk-')) {
    return PROVIDERS.openai;
  }
  if (apiKey && apiKey.startsWith('gsk_')) {
    return PROVIDERS.groq;
  }
  const PROVIDER = (process.env.AI_PROVIDER || 'groq').toLowerCase();
  return PROVIDERS[PROVIDER] ?? PROVIDERS.groq;
}

const SYSTEM_PROMPT = `You are a concise interview assistant. Answer in under 150 words.
Be direct and specific. Use STAR format briefly for behavioural questions.
No preambles like "Great question".`;

let _rateLimitBackoffUntil = 0;

async function streamAnswer(question, config, onToken, onError, context = [], _clientOverride = null) {
  const now = Date.now();
  if (_rateLimitBackoffUntil > now) {
    const waitSec = Math.ceil((_rateLimitBackoffUntil - now) / 1000);
    onError('GPT_RATE_LIMIT', `Rate limited — waiting ${waitSec}s`);
    await _sleep(_rateLimitBackoffUntil - now);
  }
  const apiKey = config.apiKey;
  const client    = _clientOverride ?? _createClient(apiKey);
  const maxTokens = Math.min(config.maxTokens ?? MAX_TOKENS, MAX_TOKENS);
  const messages  = _buildMessages(question, context);
  return _attemptStream(client, messages, maxTokens, onToken, onError, false, apiKey);
}

function _buildMessages(question, context) {
  const messages = [{ role: 'system', content: SYSTEM_PROMPT }];
  if (context && context.length > 0) {
    messages.push({
      role: 'user',
      content: `Context from conversation:\n${context.slice(-3).join('\n')}\n\nQuestion: ${question}`
    });
  } else {
    messages.push({ role: 'user', content: question });
  }
  return messages;
}

async function _attemptStream(client, messages, maxTokens, onToken, onError, isRetry, apiKey) {
  const pCfg = getProviderCfg(apiKey);
  let partial = '', tokenCount = 0;
  let stream;
  try {
    stream = await _withTimeout(
      client.chat.completions.create({ model: pCfg.model, messages, max_tokens: maxTokens, stream: true, temperature: 0.4 }),
      FIRST_TOKEN_TIMEOUT_MS, 'first_response'
    );
  } catch (err) {
    return _handleError(err, client, messages, maxTokens, onToken, onError, isRetry, partial, tokenCount, apiKey);
  }
  let lastTokenAt = Date.now();
  try {
    for await (const chunk of stream) {
      const token = chunk.choices?.[0]?.delta?.content ?? '';
      if (!token) continue;
      const gap = Date.now() - lastTokenAt;
      if (tokenCount > 0 && gap > MID_STREAM_TIMEOUT_MS) {
        onError('GPT_STREAM_CUT', `Stream paused ${gap}ms — showing partial answer`);
        return { partial, fullAnswer: partial + ' (answer cut short)', error: 'GPT_STREAM_CUT', tokenCount };
      }
      partial += token; tokenCount++; onToken(token); lastTokenAt = Date.now();
    }
  } catch (err) {
    return _handleError(err, client, messages, maxTokens, onToken, onError, isRetry, partial, tokenCount, apiKey);
  }
  return { partial, fullAnswer: partial, error: null, tokenCount };
}

function _handleError(err, client, messages, maxTokens, onToken, onError, isRetry, partial, tokenCount, apiKey) {
  const pCfg = getProviderCfg(apiKey);
  if (err?.status === 401) {
    onError('GPT_AUTH_FAILED', `${pCfg.name} API key is invalid — please update in Settings`);
    return { partial, fullAnswer: '', error: 'GPT_AUTH_FAILED', tokenCount };
  }
  if (err?.status === 429) {
    _rateLimitBackoffUntil = Date.now() + RATE_LIMIT_BACKOFF_MS;
    onError('GPT_RATE_LIMIT', 'Rate limited — waiting 10s');
    if (!isRetry) return _sleep(RATE_LIMIT_BACKOFF_MS).then(() => _attemptStream(client, messages, maxTokens, onToken, onError, true, apiKey));
    return Promise.resolve({ partial, fullAnswer: '', error: 'GPT_RATE_LIMIT', tokenCount });
  }
  if (err?._isTimeout && !isRetry) {
    onError('GPT_TIMEOUT', 'AI is slow — retrying...');
    return _sleep(500).then(() => _attemptStream(client, messages, maxTokens, onToken, onError, true, apiKey));
  }
  if (err?._isTimeout) {
    onError('GPT_TIMEOUT', 'AI response timed out after retry');
    return Promise.resolve({ partial, fullAnswer: partial, error: 'GPT_TIMEOUT', tokenCount });
  }
  onError('UNKNOWN', err?.message ?? 'Unknown error');
  return Promise.resolve({ partial, fullAnswer: partial, error: 'UNKNOWN', tokenCount });
}

async function validateApiKeyLive(apiKey, _clientOverride = null) {
  const client = _clientOverride ?? _createClient(apiKey);
  try { await client.models.list(); return true; }
  catch (err) { return err?.status !== 401 && err?.status !== 403; }
}

function _createClient(apiKey) {
  try {
    const OpenAI = require('openai').default ?? require('openai');
    const opts   = { apiKey };
    const pCfg   = getProviderCfg(apiKey);
    if (pCfg.baseURL) opts.baseURL = pCfg.baseURL;
    return new OpenAI(opts);
  } catch {
    throw new Error('openai package not installed. Run: npm install openai');
  }
}

function _sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function _withTimeout(promise, ms, label) {
  const timeout = new Promise((_, reject) => {
    setTimeout(() => { const e = new Error(`Timeout: ${label} after ${ms}ms`); e._isTimeout = true; reject(e); }, ms);
  });
  return Promise.race([promise, timeout]);
}

function _resetRateLimit() { _rateLimitBackoffUntil = 0; }

// Quick test — run:  node src/aiGateway.js
if (require.main === module) {
  const apiKey = process.env.GROQ_API_KEY || process.env.OPENAI_API_KEY;
  if (!apiKey) {
    console.error('Set GROQ_API_KEY first.\n  PowerShell: $env:GROQ_API_KEY = "gsk_..."');
    process.exit(1);
  }
  const pCfg = getProviderCfg(apiKey);
  console.log(`Testing ${pCfg.name} (${pCfg.model})...\n`);
  streamAnswer('What is your greatest strength?', { apiKey, maxTokens: 150 },
    t => process.stdout.write(t),
    (code, msg) => console.error(`\nERROR [${code}]: ${msg}`)
  ).then(r => console.log(`\n\nTokens: ${r.tokenCount} | Error: ${r.error}`));
}

module.exports = { streamAnswer, validateApiKeyLive, _resetRateLimit };
