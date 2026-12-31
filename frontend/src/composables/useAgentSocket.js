import { ref, onMounted, onUnmounted } from 'vue';

export function useAgentSocket(onUpdate) {
  const ws = ref(null);
  const connected = ref(false);
  const busy = ref(false);
  const messages = ref([]);
  let reconnectTimer = null;

  const connect = () => {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const sock = new WebSocket(`${proto}//${location.host}/ws`);

    sock.onopen = () => {
      connected.value = true;
    };

    sock.onclose = () => {
      connected.value = false;
      busy.value = false;
      reconnectTimer = setTimeout(connect, 2000);
    };

    sock.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      const last = messages.value[messages.value.length - 1];
      if (data.type === 'token' && last?.role === 'bot') {
        last.text += data.text;
        onUpdate?.();
      } else if (data.type === 'done') {
        if (last?.role === 'bot' && data.reply) {
          last.text = data.reply;
        }
        busy.value = false;
        onUpdate?.();
      } else if (data.type === 'error') {
        if (last?.role === 'bot') last.text = `Error: ${data.message}`;
        busy.value = false;
      }
    };

    ws.value = sock;
  };

  const sendPrompt = (text, images = []) => {
    if (!ws.value || !connected.value || busy.value || !text.trim()) return;
    messages.value.push({ role: 'user', text: text.trim(), images });
    messages.value.push({ role: 'bot', text: '', images: [] });
    busy.value = true;
    onUpdate?.();
    ws.value.send(JSON.stringify({ prompt: text.trim(), images }));
  };

  const clear = () => {
    messages.value = [];
  };

  onMounted(connect);
  onUnmounted(() => {
    clearTimeout(reconnectTimer);
    ws.value?.close();
  });

  return { connected, busy, messages, sendPrompt, clear };
}
