<script setup>
import { ref, nextTick } from 'vue';
import ActionBar from './components/ActionBar.vue';
import ChatMessage from './components/ChatMessage.vue';
import { useAgentSocket } from './composables/useAgentSocket';

const prompt = ref('');
const imagePath = ref('');
const chatEl = ref(null);

const scrollBottom = () =>
  nextTick(() => {
    if (chatEl.value) chatEl.value.scrollTop = chatEl.value.scrollHeight;
  });

const { connected, busy, messages, sendPrompt, clear } = useAgentSocket(scrollBottom);

const submit = () => {
  const imgs = imagePath.value.trim() ? [imagePath.value.trim()] : [];
  if (!prompt.value.trim()) return;
  const text = prompt.value;
  prompt.value = '';
  sendPrompt(text, imgs);
};
</script>

<template>
  <div class="shell">
    <header>
      <div class="brand">rust-ai · Local Agent</div>
      <div class="status" :class="connected ? 'ok' : 'off'">
        {{ connected ? 'WebSocket Connected' : 'Disconnected' }}
      </div>
    </header>

    <ActionBar :disabled="!connected || busy" @action="sendPrompt($event)" @clear="clear" />

    <main ref="chatEl" class="chat">
      <ChatMessage v-for="(m, i) in messages" :key="i" :message="m" />
    </main>

    <form @submit.prevent="submit">
      <input v-model="imagePath" class="img-input" placeholder="Optional image/video path..." />
      <input v-model="prompt" placeholder="Ask anything or run a web action..." autofocus />
      <button type="submit" :disabled="!connected || busy">
        {{ busy ? 'Streaming...' : 'Send' }}
      </button>
    </form>
  </div>
</template>

<style scoped>
.shell {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: #0b1120;
  color: #e2e8f0;
  font-family: system-ui, -apple-system, sans-serif;
}
header {
  padding: 12px 20px;
  background: #111827;
  border-bottom: 1px solid #1f2937;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.brand {
  font-weight: 700;
  font-size: 16px;
  color: #38bdf8;
}
.status {
  font-size: 12px;
  padding: 4px 10px;
  border-radius: 999px;
  background: #1f2937;
}
.status.ok {
  color: #4ade80;
  border: 1px solid #166534;
}
.status.off {
  color: #f87171;
  border: 1px solid #7f1d1d;
}
.chat {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
form {
  display: flex;
  gap: 8px;
  padding: 12px 20px;
  background: #111827;
  border-top: 1px solid #1f2937;
}
input {
  flex: 1;
  padding: 10px 14px;
  border-radius: 8px;
  border: 1px solid #374151;
  background: #0b1120;
  color: #f8fafc;
  font-size: 14px;
}
.img-input {
  max-width: 240px;
}
button {
  padding: 10px 20px;
  border-radius: 8px;
  border: 0;
  background: #0ea5e9;
  color: #fff;
  font-weight: 600;
  cursor: pointer;
}
button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
</style>
