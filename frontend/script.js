const launcher = document.getElementById('chat-launcher');
const panel = document.getElementById('chat-panel');
const closeBtn = document.getElementById('chat-close');
const form = document.getElementById('chat-form');
const input = document.getElementById('chat-text');
const messages = document.getElementById('chat-messages');

launcher.addEventListener('click', () => panel.classList.toggle('hidden'));
closeBtn.addEventListener('click', () => panel.classList.add('hidden'));

function addMsg(role, text) {
  const el = document.createElement('div');
  el.className = `msg ${role}`;
  el.innerHTML = `<div class="role">${role}</div><div class="bubble">${text}</div>`;
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const content = input.value.trim();
  if (!content) return;
  addMsg('user', content);
  input.value = '';
  addMsg('assistant', 'Thinking…');

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ query: content })
    });
    const data = await res.json();
    const last = messages.querySelector('.msg.assistant:last-child .bubble');
    last.textContent = data.reply || 'Sorry, no reply.';
  } catch (err) {
    const last = messages.querySelector('.msg.assistant:last-child .bubble');
    last.textContent = 'Network error. Please try again.';
  }
});
