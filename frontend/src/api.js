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

// ---------- 브라우저 ID (로그인 대신 "한 사람"을 세는 기준) ----------
// 서버가 서명해서 내준 값을 저장해 두고 질문마다 헤더로 보냅니다. 한쪽이 지워져도 남도록 두 곳에 둡니다.
const VISITOR_KEY = 'byg_visitor'
// 개발자 키: 주소 끝에 #dev=키 를 붙여 한 번 열면 이 브라우저에 저장되고, 그 뒤로는 질문 수 제한을 건너뜁니다.
const DEV_KEY = 'byg_dev_key'
// Cloudflare Turnstile(사람 확인) 사이트 키. 비워 두면 확인 없이 ID를 받습니다.
const TURNSTILE_SITE_KEY = import.meta.env.VITE_TURNSTILE_SITE_KEY || ''

function stored(key) {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function store(key, value) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // 저장 공간을 못 써도 계속합니다.
  }
}

const devMatch = location.hash.match(/^#dev=(.+)$/)
if (devMatch) {
  store(DEV_KEY, decodeURIComponent(devMatch[1]))
  history.replaceState(null, '', location.pathname + location.search)
}

function savedVisitor() {
  const cookie = document.cookie.split('; ').find((item) => item.startsWith(`${VISITOR_KEY}=`))
  return stored(VISITOR_KEY) || (cookie ? cookie.slice(VISITOR_KEY.length + 1) : null)
}

function saveVisitor(token) {
  store(VISITOR_KEY, token)
  document.cookie = `${VISITOR_KEY}=${token}; max-age=31536000; path=/; SameSite=Lax`
}

function requestHeaders() {
  const headers = { 'Content-Type': 'application/json' }
  const visitor = savedVisitor()
  const devKey = stored(DEV_KEY)
  if (visitor) headers['X-Visitor-Id'] = visitor
  if (devKey) headers['X-Dev-Key'] = devKey
  return headers
}

// 보이지 않는 사람 확인을 거쳐 토큰을 받습니다. 대부분 클릭 없이 끝나고, 필요할 때만 오른쪽 아래에 확인 상자가 뜹니다.
// 확인이 한 번 실패해도 Turnstile이 스스로 다시 시도하므로 바로 포기하지 않고 이 시간까지 기다립니다.
const HUMAN_CHECK_TIMEOUT_MS = 30_000
// 토큰을 받지 못한 이유. 서버가 사람 확인 실패(403)를 돌려주면 안내 문구 뒤에 붙여, 개발자 도구 없이도 원인이 보이게 합니다.
const HUMAN_CHECK_PROBLEMS = {
  no_key: '화면에 사람 확인 키(VITE_TURNSTILE_SITE_KEY)가 없이 빌드되었습니다.',
  script: '사람 확인 스크립트(challenges.cloudflare.com)를 불러오지 못했습니다. 광고 차단 확장을 끄고 다시 시도해 주세요.',
  timeout: '사람 확인이 제시간에 끝나지 않았습니다.',
}
let humanCheckProblem = null

function humanCheckToken() {
  humanCheckProblem = TURNSTILE_SITE_KEY ? null : 'no_key'
  if (!TURNSTILE_SITE_KEY) return Promise.resolve(null)
  return new Promise((resolve) => {
    const run = () => {
      const box = document.createElement('div')
      box.style.cssText = 'position:fixed;right:12px;bottom:12px;z-index:1000'
      document.body.appendChild(box)
      let widget = null
      const finish = (token) => {
        clearTimeout(giveUp)
        if (widget !== null) window.turnstile.remove(widget)
        box.remove()
        resolve(token)
      }
      const giveUp = setTimeout(() => {
        humanCheckProblem = 'timeout'
        finish(null)
      }, HUMAN_CHECK_TIMEOUT_MS)
      widget = window.turnstile.render(box, {
        sitekey: TURNSTILE_SITE_KEY,
        callback: finish,
        'error-callback': (code) => {
          // 원인을 찾을 수 있게 코드를 남깁니다. true 를 돌려주면 Turnstile이 다시 시도합니다.
          console.warn('사람 확인(Turnstile) 오류:', code)
          return true
        },
      })
    }
    if (window.turnstile) return run()
    const script = document.createElement('script')
    script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'
    script.onload = run
    script.onerror = () => {
      script.remove() // 다음 시도에서 다시 불러올 수 있게 지웁니다.
      humanCheckProblem = 'script'
      resolve(null)
    }
    document.head.appendChild(script)
  })
}

let issuing = null

// 저장된 ID가 없으면(또는 서버가 받아 주지 않았으면) 새로 받습니다.
// 연결 문제면 그냥 넘어가서 질문 요청 쪽의 연결 오류 안내가 나오게 하고, 발급이 막혔으면 서버의 안내 문구를 보여 줍니다.
function ensureVisitor(renew = false) {
  if (!renew && savedVisitor()) return Promise.resolve()
  if (!issuing) {
    issuing = (async () => {
      const request = async () => {
        const token = await humanCheckToken()
        return fetch(`${API_BASE}/travel/visitor`, {
          method: 'POST',
          headers: requestHeaders(),
          body: JSON.stringify({ turnstile_token: token }),
        })
      }
      let response
      try {
        response = await request()
        // 사람 확인이 실패했으면 새 토큰으로 한 번만 더 해 봅니다(토큰은 한 번만 쓸 수 있습니다).
        if (response.status === 403) response = await request()
      } catch {
        return
      }
      if (response.ok) {
        saveVisitor((await response.json()).visitor_id)
      } else if (response.status === 429 || response.status === 403) {
        const detail = await response.json().then((body) => body.detail).catch(() => null)
        const hint = response.status === 403 && humanCheckProblem ? ` (${HUMAN_CHECK_PROBLEMS[humanCheckProblem]})` : ''
        throw new ChatError((typeof detail === 'string' ? detail : MESSAGES.limit) + hint, 'limit')
      }
    })().finally(() => {
      issuing = null
    })
  }
  return issuing
}

// 무료 서버는 한동안 요청이 없으면 잠들고, 깨는 데 1분쯤 걸립니다.
// 화면을 열 때 가벼운 주소(/health)를 먼저 불러, 사용자가 질문을 적는 동안 서버가 깨어나게 합니다.
// 깨어나는 중에 질문을 보내면, 깨어날 때까지 기다린 뒤 보냅니다(대기 제한 50초에 걸리지 않게).
const WAKE_TIMEOUT_MS = 90_000
// 이 시간 동안 서버와 주고받은 것이 없으면 다시 잠들었을 수 있다고 보고 한 번 더 깨웁니다.
const AWAKE_FOR_MS = 10 * 60_000
let waking = null
let lastAwake = 0

export function wakeServer() {
  if (Date.now() - lastAwake < AWAKE_FOR_MS) return Promise.resolve(true)
  if (!waking) {
    waking = fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(WAKE_TIMEOUT_MS) })
      .then((response) => {
        if (response.ok) lastAwake = Date.now()
        return response.ok
      })
      .catch(() => false)
      .finally(() => {
        waking = null
      })
  }
  return waking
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
    // 서버가 깨어나는 중이면 기다립니다. 실패해도 그대로 보내서 아래의 연결 오류 안내가 나오게 합니다.
    // 기다리는 동안 화면이 "서버 준비 중" 안내를 띄우도록 waking / awake 를 알립니다(서버가 보내는 이벤트가 아닙니다).
    const asleep = Date.now() - lastAwake >= AWAKE_FOR_MS
    if (asleep) onEvent('waking', {})
    await Promise.race([
      wakeServer(),
      new Promise((resolve) => signal?.addEventListener('abort', resolve, { once: true })),
    ])
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')
    if (asleep) onEvent('awake', {})

    await ensureVisitor()
    if (signal?.aborted) throw new DOMException('Aborted', 'AbortError')

    const post = async () => {
      resetTimer()
      try {
        return await fetch(`${API_BASE}/travel/chat/stream`, {
          method: 'POST',
          headers: requestHeaders(),
          body: JSON.stringify(body),
          signal: controller.signal,
        })
      } catch (error) {
        if (signal?.aborted) throw error
        throw new ChatError(timedOut ? MESSAGES.timeout : MESSAGES.network, timedOut ? 'timeout' : 'network')
      }
    }
    let response = await post()
    if (response.status === 401) {
      // 서버가 저장된 ID를 받아 주지 않은 경우(예: 서버의 서명 키가 바뀜). 새로 받아 한 번만 더 보냅니다.
      await ensureVisitor(true)
      response = await post()
    }

    if (response.status === 429) {
      // 질문 수 제한이나 하루 사용량 상한에 걸린 경우. 서버가 보낸 안내 문구를 그대로 보여 줍니다.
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
      lastAwake = Date.now()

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

/**
 * 추천 질문 가이드(주제 9개와 자주 가는 나라)의 최신 값. 서버가 깨어난 뒤에 받습니다.
 * 실패하면 null 을 돌려주고 화면은 미리 넣어 둔 기본값(guideDefaults.json)을 그대로 씁니다.
 */
export async function fetchGuide() {
  try {
    await wakeServer()
    const response = await fetch(`${API_BASE}/travel/guide`)
    return response.ok ? await response.json() : null
  } catch {
    return null
  }
}
