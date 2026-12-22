// /travel/chat/stream 을 불러 SSE 이벤트를 하나씩 넘겨줍니다.
// EventSource는 GET만 되므로 fetch로 POST하고 본문 스트림을 직접 읽습니다.

const API_BASE = (import.meta.env.VITE_API_BASE || 'http://localhost:8000').replace(/\/$/, '')

// 서버가 이 시간 동안 아무 이벤트도 보내지 않으면 끊습니다(서버 쪽 제한 45초보다 조금 길게).
const IDLE_TIMEOUT_MS = 50_000

export class ChatError extends Error {
  constructor(message, kind) {
    super(message)
    this.kind = kind
  }
}

const MESSAGES = {
  network: '서버에 연결하지 못했습니다. FastAPI 서버가 켜져 있는지 확인해 주세요.',
  timeout: '응답이 너무 오래 걸려 중단했습니다. 잠시 뒤 다시 시도해 주세요.',
  server: '답변을 만드는 중 문제가 생겼습니다. 잠시 뒤 다시 시도해 주세요.',
  invalid: '질문을 보내지 못했습니다. 내용을 확인해 주세요.',
  limit: '지금은 질문을 더 받을 수 없어요. 잠시 뒤 다시 시도해 주세요.',
}

/**
 * @param {{question: string, history: {question: string, answer: string}[], input_type: 'typed' | 'suggested'}} body
 * @param {(event: string, data: any) => void} onEvent
 * @param {AbortSignal} [signal] 사용자가 "중지"를 누르면 끊기 위한 신호
 */
export async function streamChat(body, onEvent, signal) {
  const controller = new AbortController()
  let timedOut = false
  let timer
  const resetTimer = () => {
    clearTimeout(timer)
    timer = setTimeout(() => {
      timedOut = true
      controller.abort()
    }, IDLE_TIMEOUT_MS)
  }
  const onUserAbort = () => controller.abort()
  signal?.addEventListener('abort', onUserAbort)

  try {
    resetTimer()
    let response
    try {
      response = await fetch(`${API_BASE}/travel/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      })
    } catch (error) {
      if (signal?.aborted) throw error
      throw new ChatError(timedOut ? MESSAGES.timeout : MESSAGES.network, timedOut ? 'timeout' : 'network')
    }

    if (response.status === 429) {
      // 요청 수 제한이나 하루 사용량 상한에 걸린 경우. 서버가 보낸 안내 문구를 그대로 보여 줍니다.
      const detail = await response.json().then((body) => body.detail).catch(() => null)
      throw new ChatError(typeof detail === 'string' ? detail : MESSAGES.limit, 'limit')
    }
    if (!response.ok) {
      throw new ChatError(response.status === 422 ? MESSAGES.invalid : MESSAGES.server, 'server')
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let finished = false

    while (true) {
      let chunk
      try {
        chunk = await reader.read()
      } catch (error) {
        if (signal?.aborted) throw error
        throw new ChatError(timedOut ? MESSAGES.timeout : MESSAGES.network, timedOut ? 'timeout' : 'network')
      }
      if (chunk.done) break
      resetTimer()

      buffer += decoder.decode(chunk.value, { stream: true })
      // 이벤트는 빈 줄로 구분됩니다. 마지막 조각은 아직 덜 왔을 수 있으니 남겨 둡니다.
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop()

      for (const block of blocks) {
        const parsed = parseBlock(block)
        if (!parsed) continue
        if (parsed.event === 'error') {
          throw new ChatError(parsed.data.message || MESSAGES.server, parsed.data.kind || 'server')
        }
        if (parsed.event === 'done') finished = true
        onEvent(parsed.event, parsed.data)
      }
    }

    // done 없이 끊겼다면 답이 중간에 잘린 것입니다.
    if (!finished) throw new ChatError(MESSAGES.network, 'network')
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', onUserAbort)
  }
}

function parseBlock(block) {
  let event = 'message'
  const data = []
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) data.push(line.slice(5).trim())
  }
  if (!data.length) return null
  try {
    return { event, data: JSON.parse(data.join('\n')) }
  } catch {
    return null
  }
}

/**
 * 답변 평가(👍/👎)를 저장합니다. 저장됐으면 true.
 * @param {{log_id: string, rating: 'up' | 'down', reason?: string | null, comment?: string}} body
 */
export async function sendFeedback(body) {
  try {
    const response = await fetch(`${API_BASE}/travel/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    return response.ok
  } catch {
    return false
  }
}

/** 추천 질문 가이드(주제 9개와 자주 가는 나라). 실패하면 null 을 돌려주고 화면은 가이드 없이 동작합니다. */
export async function fetchGuide() {
  try {
    const response = await fetch(`${API_BASE}/travel/guide`)
    return response.ok ? await response.json() : null
  } catch {
    return null
  }
}
