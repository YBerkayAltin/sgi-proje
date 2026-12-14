// Local CDP bridge for the Stage 8 window-capture test. Requires Node.js with WebSocket.
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { setTimeout as delay } from 'node:timers/promises';

const profile = process.argv[2];
let target;
for (let attempt = 0; attempt < 100 && !target; attempt++) {
  try {
    const [port] = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n');
    const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    target = tabs.find(tab => tab.type === 'page' && tab.url.endsWith('/window_probe.html'));
  } catch {
    // The headed browser is still opening its isolated profile.
  }
  if (!target) await delay(150);
}
if (!target) throw new Error('Local capture test tab unavailable');

const socket = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  socket.addEventListener('open', resolve, { once: true });
  socket.addEventListener('error', reject, { once: true });
});
let nextId = 0;
const pending = new Map();
socket.addEventListener('message', event => {
  const reply = JSON.parse(event.data);
  pending.get(reply.id)?.(reply);
});
console.log(JSON.stringify({ ready: true }));
for await (const line of createInterface({ input: process.stdin })) {
  const id = ++nextId;
  const completed = new Promise(resolve => pending.set(id, resolve));
  const request = JSON.parse(line);
  const command = typeof request === 'string' ? {method: 'Runtime.evaluate', params: {
    expression: request, userGesture: true, returnByValue: true
  }} : request;
  socket.send(JSON.stringify({id, ...command}));
  let onClose;
  let timer;
  const reply = await Promise.race([completed, new Promise(resolve => {
    timer = setTimeout(() => resolve({error: 'CDP timeout'}), 8000);
    onClose = () => resolve({error: 'CDP socket closed'});
    socket.addEventListener('close', onClose);
  })]);
  clearTimeout(timer);
  socket.removeEventListener('close', onClose);
  pending.delete(id);
  console.log(JSON.stringify(reply.error ? {bridge_error: reply.error} :
    reply.result?.exceptionDetails ? null : reply.result?.result?.value ?? null));
}
socket.close();
