<script setup>
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import { ChatError, fetchGuide, streamChat, wakeServer } from './api.js'
import ChatMessage from './components/ChatMessage.vue'
import defaultGuide from './guideDefaults.json'

// 서버는 최근 6턴만 쓰므로 그만큼만 보냅니다.
const HISTORY_TURNS = 6
const STORAGE_KEY = 'before-you-go:messages'

// 화면의 대화는 이 탭 안에만 둡니다(탭을 닫으면 사라집니다).
// 서버에는 질문과 답변이 한 건씩 로그(travel_qa_log)로 남습니다.
const messages = ref(loadMessages())
const draft = ref('')
const busy = ref(false)
const listEl = ref(null)
const inputEl = ref(null)
let abortController = null
let nextId = messages.value.reduce((max, m) => Math.max(max, m.id), 0) + 1

// 추천 질문 가이드: 주제 9개와 질문 문구. 잠든 서버가 깨어나는 1분 동안에도 버튼이 보이도록
// 화면에 넣어 둔 기본값(guideDefaults.json)으로 시작하고, 서버(GET /travel/guide) 값이 오면 그것으로 바꿉니다.
// 두 값이 같은지는 tests/test_travel.py 가 확인합니다. 주제를 바꿀 때는 services/travel/guide.py 와 함께 고칩니다.
const guide = ref(defaultGuide)
const guideCountry = ref('') // 첫 화면에서 고르거나 적은 나라
const guideTopic = ref(null) // 첫 화면에서 고른 주제

onMounted(async () => {
  wakeServer() // 잠든 서버를 미리 깨웁니다. 결과는 기다리지 않습니다.
  const latest = await fetchGuide()
  // 같으면 그대로 둡니다(버튼을 다시 그리지 않아 화면이 깜빡이지 않습니다).
  if (latest && JSON.stringify(latest) !== JSON.stringify(guide.value)) guide.value = latest
})

// 대화 중에는 가장 최근에 답한 나라로 추천 질문을 만듭니다.
const activeCountry = computed(() => {
  for (let i = messages.value.length - 1; i >= 0; i--) {
    const label = messages.value[i].countryLabels?.[0]
    if (label) return label
  }
  return guideCountry.value.trim()
})

// 첫 화면에서는 나라와 주제를 어느 쪽부터 골라도 됩니다.
// 하나만 고르면 기다리고, 둘 다 정해지면 질문을 보냅니다. 고른 것을 다시 누르면 취소됩니다.
function pickCountry(name) {
  guideCountry.value = guideCountry.value.trim() === name ? '' : name
  sendIfReady()
}

function pickTopic(topic) {
  guideTopic.value = guideTopic.value?.id === topic.id ? null : topic
  sendIfReady()
}

function sendIfReady() {
  const country = guideCountry.value.trim()
  if (!country || !guideTopic.value) return
  const topic = guideTopic.value
  guideTopic.value = null
  askTopic(topic, country)
}

// 나라를 직접 적을 때는 글자마다 보내지 않고 Enter나 "질문하기"를 기다립니다.
function onCountryEnter(event) {
  if (!event.isComposing) sendIfReady()
}

function askTopic(topic, country) {
  send(topic.question.replace('{country}', country), 'suggested', topic.id)
}

// "더 물어보기"에서는 방금 물어본 주제만 뺍니다. 직접 입력한 질문 뒤에는 전부 보여 줍니다.
const followupTopics = computed(() => {
  const lastQuestion = messages.value.findLast((m) => m.role === 'user')
  return (guide.value?.topics || []).filter((topic) => topic.id !== lastQuestion?.topicId)
})

function loadMessages() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) || '[]')
    // 새로고침으로 끊긴 답변은 남기지 않습니다.
    return saved.filter((m) => m.role === 'user' || m.status === 'done')
  } catch {
    return []
  }
}

watch(
  messages,
  (value) => {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(value))
    } catch {
      // 저장 공간이 없어도 대화는 계속합니다.
    }
  },
  { deep: true },
)

function buildHistory() {
  const turns = []
  const list = messages.value
  for (let i = 0; i < list.length - 1; i++) {
    const question = list[i]
    const answer = list[i + 1]
    if (question.role !== 'user' || answer.role !== 'assistant') continue
    // 오류로 끝났거나 내용이 없는 턴은 다음 질문의 맥락으로 쓰지 않습니다.
    if (answer.kind === 'error' || !answer.text) continue
    turns.push({ question: question.text, answer: answer.text })
  }
  return turns.slice(-HISTORY_TURNS)
}

async function scrollToBottom() {
  await nextTick()
  const el = listEl.value
  if (el) el.scrollTop = el.scrollHeight
}

// inputType: 직접 입력(typed)인지 추천 질문 클릭(suggested)인지. 서버 로그에서 구분하는 데만 씁니다.
// topicId: 추천 질문일 때 고른 주제. "더 물어보기"에서 방금 물은 주제를 빼는 데만 씁니다.
async function send(text, inputType = 'typed', topicId = null) {
  const question = (text ?? draft.value).trim()
  if (!question || busy.value) return

  const history = buildHistory()
  draft.value = ''
  busy.value = true

  messages.value.push({ id: nextId++, role: 'user', text: question, inputType, topicId })
  const answer = reactive({
    id: nextId++,
    role: 'assistant',
    text: '',
    status: 'loading', // loading → streaming → done
    waking: false, // 잠든 서버가 깨어나기를 기다리는 중 (질문은 깨어나면 자동으로 보냅니다)
    kind: 'answer', // answer | abstain | clarify | error
    source: null, // fcdo | mofa
    countryLabels: [], // 답한 나라의 한국어 이름 (추천 질문에 씀)
    ingredients: [], // 상비약 질문일 때, 이 나라 안내에서 확인된 성분
    notices: [], // 문서에 없는 부분의 고정 안내 (한국 법 등)
    sources: [],
    citations: [],
    license: '',
    firstTokenMs: null,
    totalMs: null,
    stopped: false,
    logId: null, // 서버 로그 번호. 있을 때만 👍/👎를 보여 줍니다.
    feedback: null, // { rating, reason, comment }
  })
  messages.value.push(answer)
  scrollToBottom()

  const startedAt = performance.now()
  const markFirst = () => {
    if (answer.firstTokenMs === null) answer.firstTokenMs = Math.round(performance.now() - startedAt)
  }
  abortController = new AbortController()

  try {
    await streamChat(
      { question, history, input_type: inputType },
      (event, data) => {
        if (event === 'waking' || event === 'awake') {
          answer.waking = event === 'waking'
        } else if (event === 'search') {
          answer.source = data.source
          answer.countryLabels = data.country_labels || []
          answer.notices = data.notices || []
          answer.ingredients = data.ingredients || []
        } else if (event === 'sources') {
          answer.sources = data
        } else if (event === 'delta') {
          markFirst()
          answer.status = 'streaming'
          answer.text += data.content
        } else if (event === 'abstain' || event === 'clarify') {
          markFirst()
          answer.kind = event
          answer.text = data.message
        } else if (event === 'done') {
          answer.citations = data.citations || []
          answer.license = data.license || ''
          answer.source = data.source || answer.source
          answer.logId = data.log_id || null
        }
        scrollToBottom()
      },
      abortController.signal,
    )
  } catch (error) {
    if (abortController.signal.aborted) {
      answer.stopped = true
      // 한 글자도 받기 전에 멈췄으면 빈 말풍선 대신 안내를 남깁니다.
      if (!answer.text) {
        answer.kind = 'error'
        answer.text = '답변을 중지했습니다.'
      }
    } else {
      answer.kind = 'error'
      answer.text =
        error instanceof ChatError ? error.message : '알 수 없는 문제가 생겼습니다. 다시 시도해 주세요.'
    }
  } finally {
    answer.totalMs = Math.round(performance.now() - startedAt)
    answer.status = 'done'
    answer.waking = false
    busy.value = false
    abortController = null
    scrollToBottom()
    nextTick(() => inputEl.value?.focus())
  }
}

function stop() {
  abortController?.abort()
}

function retry(message) {
  const index = messages.value.findIndex((m) => m.id === message.id)
  const question = messages.value[index - 1]
  if (!question || busy.value) return
  // 실패한 질문과 오류 안내를 지우고 같은 질문을 다시 보냅니다.
  messages.value.splice(index - 1, 2)
  send(question.text, question.inputType, question.topicId)
}

function reset() {
  stop()
  messages.value = []
  draft.value = ''
  guideCountry.value = ''
  guideTopic.value = null
  inputEl.value?.focus()
}

function onKeydown(event) {
  // 한글 조합 중의 Enter는 글자 확정이므로 보내지 않습니다.
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    send()
  }
}
</script>

<template>
  <div class="app">
    <header class="topbar">
      <div>
        <h1>Before You Go</h1>
        <p>떠나기 전에 확인하는 현지 법과 주의사항</p>
      </div>
      <button v-if="messages.length" class="ghost" type="button" @click="reset">새 대화</button>
    </header>

    <main ref="listEl" class="messages">
      <section v-if="!messages.length" class="welcome">
        <h2>어느 나라로 떠나시나요?</h2>
        <p class="intro">떠나기 전에 주의할 점을 미리 확인해 보세요.</p>
        <p class="intro">나라와 주제를 고르거나 직접 질문해 주세요.</p>
        <section v-if="guide" class="guide" aria-label="추천 질문">
          <div class="guide-country">
            <label for="guide-country">나라</label>
            <input
              id="guide-country"
              v-model="guideCountry"
              type="text"
              placeholder="직접 입력"
              aria-label="나라 직접 입력"
              autocomplete="off"
              @keydown.enter.prevent="onCountryEnter"
            />
            <button v-if="guideTopic && guideCountry.trim()" class="chip ask" type="button" @click="sendIfReady">
              질문하기
            </button>
            <button
              v-for="name in guide.countries"
              :key="name"
              class="chip"
              :class="{ active: guideCountry.trim() === name }"
              :aria-pressed="guideCountry.trim() === name"
              type="button"
              @click="pickCountry(name)"
            >
              {{ name }}
            </button>
          </div>
          <p v-if="guideTopic || guideCountry.trim()" class="guide-hint waiting" role="status">
            <template v-if="guideTopic && guideCountry.trim()">
              Enter나 질문하기를 누르면 {{ guideCountry.trim() }}의 {{ guideTopic.title }} 질문을 보냅니다.
            </template>
            <template v-else-if="guideTopic">다음으로 나라를 고르거나 적어 주세요.</template>
            <template v-else-if="guideCountry.trim()">다음으로 궁금한 주제를 골라 주세요.</template>
          </p>
          <h3>미리 알아 두면 좋은 {{ guide.topics.length }}가지 주제</h3>
          <div class="topics">
            <button v-for="topic in guide.topics" :key="topic.id" class="topic" :class="{ active: guideTopic?.id === topic.id }" :aria-pressed="guideTopic?.id === topic.id" type="button" @click="pickTopic(topic)">
              <strong>{{ guideCountry.trim() ? `${guideCountry.trim()}의 ${topic.title}` : topic.title }}</strong>
              <span>{{ topic.keywords.join(' · ') }}</span>
            </button>
          </div>
        </section>
      </section>

      <ChatMessage
        v-for="message in messages"
        :key="message.id"
        :message="message"
        :can-retry="!busy"
        @retry="retry(message)"
      />
    </main>

    <footer class="composer">
      <div v-if="guide && messages.length && activeCountry && !busy" class="followups">
        <span class="followups-label">{{ activeCountry }} 더 물어보기</span>
        <button
          v-for="topic in followupTopics"
          :key="topic.id"
          class="chip"
          type="button"
          :title="topic.keywords.join(' · ')"
          @click="askTopic(topic, activeCountry)"
        >
          {{ topic.title }}
        </button>
      </div>
      <form @submit.prevent="send()">
        <textarea
          ref="inputEl"
          v-model="draft"
          rows="1"
          placeholder="예: 일본에 감기약 가져가도 돼?"
          aria-label="질문 입력"
          autofocus
          @keydown="onKeydown"
        ></textarea>
        <button v-if="busy" class="stop" type="button" @click="stop">중지</button>
        <button v-else class="send" type="submit" :disabled="!draft.trim()">보내기</button>
      </form>
      <p class="disclaimer">
        영국 외교부(FCDO) 여행 권고를 근거로 답하고, 비자·대사관·여행경보는 대한민국 외교부 자료로 답합니다.
        참고용 안내이며 법률 자문이 아닙니다. 출발 전 각국 정부의 공식 안내를 다시 확인하세요.
      </p>
    </footer>
  </div>
</template>
