<script setup>
import { computed } from 'vue'
import FeedbackBar from './FeedbackBar.vue'

const props = defineProps({
  message: { type: Object, required: true },
  canRetry: { type: Boolean, default: true },
})
defineEmits(['retry'])

const NOTICE_TITLES = {
  abstain: '답변을 보류했습니다',
  clarify: '나라를 알려 주세요',
  error: '문제가 생겼습니다',
}

const sourceByNumber = computed(() => {
  const map = new Map()
  for (const source of props.message.sources || []) map.set(source.number, source)
  return map
})

// 답변 글을 일반 글 / 굵은 글 / 인용 번호 / 링크 조각으로 나눕니다.
// v-html을 쓰지 않으므로 모델이 만든 글이 HTML로 실행될 일이 없습니다.
const TOKEN = /\[(?:문서\s*)?(\d+)\]|\*\*(.+?)\*\*|(https?:\/\/[^\s)]+)/g

const parts = computed(() => {
  const text = props.message.text || ''
  const result = []
  let last = 0
  for (const match of text.matchAll(TOKEN)) {
    if (match.index > last) result.push({ type: 'text', value: text.slice(last, match.index) })
    if (match[1]) {
      const source = sourceByNumber.value.get(Number(match[1]))
      result.push(source ? { type: 'cite', source } : { type: 'text', value: match[0] })
    } else if (match[2]) {
      result.push({ type: 'bold', value: match[2] })
    } else {
      result.push({ type: 'link', value: match[3] })
    }
    last = match.index + match[0].length
  }
  if (last < text.length) result.push({ type: 'text', value: text.slice(last) })
  return result
})

// 실제로 인용한 문서만 아래에 보여 줍니다.
const citedSources = computed(() => {
  const numbers = props.message.citations || []
  return numbers.map((n) => sourceByNumber.value.get(n)).filter(Boolean)
})

const isNotice = computed(() => ['abstain', 'clarify', 'error'].includes(props.message.kind))
const showFooter = computed(
  () => props.message.status === 'done' && props.message.kind === 'answer',
)

// 한국 법처럼 문서에 없는 부분의 고정 안내. 답변과 보류 모두 아래에 따로 보여 줍니다.
const LINK = /(https?:\/\/[^\s)]+)/
const notices = computed(() => {
  const done = props.message.status === 'done' && ['answer', 'abstain'].includes(props.message.kind)
  if (!done || props.message.stopped) return []
  return (props.message.notices || []).map((text) =>
    text.split(LINK).map((value, index) => ({ type: index % 2 ? 'link' : 'text', value })),
  )
})

// 성분 안내에 나오는 이 이름에 링크를 겁니다.
const MOFA_NAME = '외교부 해외안전여행'

function sourceLabel(source) {
  return `${source.country} · ${source.section}`
}

function seconds(ms) {
  return (ms / 1000).toFixed(1)
}
</script>

<template>
  <div v-if="message.role === 'user'" class="row user">
    <div class="bubble user-bubble">{{ message.text }}</div>
  </div>

  <div v-else class="row assistant">
    <!-- 무엇을 확인했는지 답변보다 먼저 밝힙니다. -->
    <div v-if="message.ingredients?.length" class="checked-note">
      <p v-for="note in message.ingredients" :key="note">
        <template v-for="(part, index) in note.split(MOFA_NAME)" :key="index">
          <a v-if="index" href="https://www.0404.go.kr" target="_blank" rel="noopener noreferrer">{{ MOFA_NAME }}</a>{{ part }}
        </template>
      </p>
    </div>

    <!-- 보류 · 되묻기 · 오류는 일반 답변과 다른 안내 카드로 보여 줍니다. -->
    <div v-if="isNotice" class="notice" :class="message.kind" role="status">
      <strong>{{ message.stopped ? '중지됨' : NOTICE_TITLES[message.kind] }}</strong>
      <p>
        <template v-for="(part, index) in parts" :key="index">
          <a v-if="part.type === 'link'" :href="part.value" target="_blank" rel="noopener noreferrer">{{ part.value }}</a>
          <template v-else>{{ part.value }}</template>
        </template>
      </p>
      <button
        v-if="message.kind === 'error' && canRetry"
        class="ghost small"
        type="button"
        @click="$emit('retry')"
      >
        다시 시도
      </button>
    </div>

    <div v-else class="bubble assistant-bubble">
      <span v-if="message.source === 'mofa' && message.status !== 'loading'" class="badge mofa">
        대한민국 외교부 기준
      </span>
      <span v-else-if="message.source === 'fcdo' && message.status !== 'loading'" class="badge fcdo">
        영국 외교부(FCDO) 권고 기준
      </span>

      <p v-if="message.status === 'loading' && message.waking" class="waking-note" role="status">
        서버를 깨우는 중이에요. 1분쯤 걸릴 수 있어요. 준비되면 질문을 자동으로 보낼게요.
      </p>
      <div v-if="message.status === 'loading'" class="typing" aria-label="답변을 준비하고 있습니다">
        <span></span><span></span><span></span>
      </div>

      <div v-else class="answer" :aria-busy="message.status === 'streaming'">
        <template v-for="(part, index) in parts" :key="index">
          <a
            v-if="part.type === 'cite'"
            class="cite"
            :href="part.source.url"
            :title="sourceLabel(part.source)"
            target="_blank"
            rel="noopener noreferrer"
            >{{ part.source.number }}</a
          >
          <strong v-else-if="part.type === 'bold'">{{ part.value }}</strong>
          <a v-else-if="part.type === 'link'" :href="part.value" target="_blank" rel="noopener noreferrer">{{ part.value }}</a>
          <template v-else>{{ part.value }}</template>
        </template>
        <span v-if="message.status === 'streaming'" class="caret"></span>
      </div>

      <p v-if="message.stopped" class="meta">중지한 답변입니다.</p>

      <template v-if="showFooter">
        <ul v-if="citedSources.length" class="sources">
          <li v-for="source in citedSources" :key="source.number">
            <a :href="source.url" target="_blank" rel="noopener noreferrer">
              <span class="num">{{ source.number }}</span>
              <span class="label">{{ sourceLabel(source) }}</span>
              <span v-if="source.updated_at" class="date">{{ source.updated_at.slice(0, 10) }}</span>
            </a>
          </li>
        </ul>
        <p v-if="message.license" class="meta">{{ message.license }}</p>
        <p v-if="message.firstTokenMs !== null" class="meta timing">
          첫 응답 {{ seconds(message.firstTokenMs) }}초 · 전체 {{ seconds(message.totalMs) }}초
        </p>
      </template>
    </div>

    <aside v-for="(notice, index) in notices" :key="index" class="korea-note">
      <strong>함께 확인할 점</strong>
      <p>
        <template v-for="(part, partIndex) in notice" :key="partIndex">
          <a v-if="part.type === 'link'" :href="part.value" target="_blank" rel="noopener noreferrer">{{ part.value }}</a>
          <template v-else>{{ part.value }}</template>
        </template>
      </p>
    </aside>

    <FeedbackBar v-if="message.status === 'done' && message.logId" :message="message" />
  </div>
</template>
