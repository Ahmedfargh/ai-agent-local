<script setup>
defineProps({
  message: { type: Object, required: true },
});
</script>

<template>
  <div class="msg" :class="message.role">
    <div v-if="message.images?.length" class="meta">
      📎 {{ message.images.join(', ') }}
    </div>
    {{ message.text || (message.role === 'bot' ? '...' : '') }}
  </div>
</template>

<style scoped>
.msg {
  max-width: 820px;
  padding: 12px 16px;
  border-radius: 12px;
  white-space: pre-wrap;
  line-height: 1.55;
  font-size: 14px;
}
.msg.user {
  align-self: flex-end;
  background: #0284c7;
  color: #fff;
}
.msg.bot {
  align-self: flex-start;
  background: #111827;
  border: 1px solid #1f2937;
  color: #e2e8f0;
}
.meta {
  font-size: 11px;
  opacity: 0.75;
  margin-bottom: 4px;
}
</style>
