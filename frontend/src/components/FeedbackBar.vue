<script setup>
import { ref } from 'vue'
import { sendFeedback } from '../api.js'

const props = defineProps({
  message: { type: Object, required: true },
})

const REASONS = [
  { id: 'wrong', label: '틀림' },
  { id: 'no_answer', label: '답 안 함' },
  { id: 'incomplete', label: '부족함' },
]

const comment = ref(props.message.feedback?.comment || '')
const saving = ref(false)
const status = ref('')

// 누르는 즉시 저장하고, 저장된 뒤에만 화면의 선택을 바꿉니다.
async function save(feedback, doneText) {
  if (saving.value) return
  saving.value = true
  const ok = await sendFeedback({ log_id: props.message.logId, ...feedback })
  saving.value = false
  if (ok) props.message.feedback = feedback
  status.value = ok ? doneText : '저장하지 못했습니다. 다시 눌러 주세요.'
}

function rate(rating) {
  if (props.message.feedback?.rating === rating) return
  if (rating === 'up') comment.value = ''
  save({ rating, reason: null, comment: '' }, '의견 고맙습니다.')
}

function pickReason(id) {
  const current = props.message.feedback
  // 같은 이유를 다시 누르면 취소합니다.
  save({ ...current, reason: current.reason === id ? null : id }, '저장했습니다.')
}

function saveComment() {
  save({ ...props.message.feedback, comment: comment.value.trim() }, '저장했습니다.')
}
</script>

<template>
  <div class="feedback">
    <div class="feedback-row">
      <button
        class="chip"
        :class="{ active: message.feedback?.rating === 'up' }"
        :aria-pressed="message.feedback?.rating === 'up'"
        :disabled="saving"
        type="button"
        aria-label="도움이 됐어요"
        title="도움이 됐어요"
        @click="rate('up')"
      >
        👍
      </button>
      <button
        class="chip"
        :class="{ active: message.feedback?.rating === 'down' }"
        :aria-pressed="message.feedback?.rating === 'down'"
        :disabled="saving"
        type="button"
        aria-label="아쉬워요"
        title="아쉬워요"
        @click="rate('down')"
      >
        👎
      </button>
      <span class="feedback-status" role="status">{{ status }}</span>
    </div>

    <template v-if="message.feedback?.rating === 'down'">
      <div class="feedback-row">
        <span class="feedback-status">어떤 점이 아쉬웠나요? (선택)</span>
        <button
          v-for="reason in REASONS"
          :key="reason.id"
          class="chip"
          :class="{ active: message.feedback.reason === reason.id }"
          :aria-pressed="message.feedback.reason === reason.id"
          :disabled="saving"
          type="button"
          @click="pickReason(reason.id)"
        >
          {{ reason.label }}
        </button>
      </div>
      <form class="feedback-row" @submit.prevent="saveComment">
        <input v-model="comment" type="text" maxlength="500" placeholder="직접 적기 (선택)" aria-label="아쉬운 점 직접 적기" />
        <button class="chip" type="submit" :disabled="saving || !comment.trim()">남기기</button>
      </form>
    </template>
  </div>
</template>
