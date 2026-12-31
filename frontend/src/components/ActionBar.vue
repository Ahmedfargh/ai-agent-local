<script setup>
defineProps({
  disabled: Boolean,
});
const emit = defineEmits(['action', 'clear']);

const actions = [
  { label: 'System Health', prompt: 'Run device_info and summarize my system health' },
  { label: 'Webcam Photo', prompt: 'Capture a photo using run_camera_tool' },
  { label: 'Record Video', prompt: 'Record a 3s video using capture_video_camera' },
];
</script>

<template>
  <div class="actions">
    <button
      v-for="a in actions"
      :key="a.label"
      class="chip"
      :disabled="disabled"
      @click="emit('action', a.prompt)"
    >
      {{ a.label }}
    </button>
    <button class="chip danger" @click="emit('clear')">Clear</button>
  </div>
</template>

<style scoped>
.actions {
  display: flex;
  gap: 8px;
  padding: 10px 20px;
  background: #0f172a;
  border-bottom: 1px solid #1e293b;
  flex-wrap: wrap;
}
.chip {
  background: #1e293b;
  color: #cbd5e1;
  border: 1px solid #334155;
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 12px;
  cursor: pointer;
}
.chip:hover:not(:disabled) {
  border-color: #38bdf8;
  color: #fff;
}
.chip.danger:hover {
  border-color: #f87171;
  color: #fecaca;
}
.chip:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
</style>
