"use strict";

const log = document.getElementById("log");
const form = document.getElementById("form");
const input = document.getElementById("message");
const send = document.getElementById("send");
const reset = document.getElementById("reset");
const greeting = log.firstElementChild.cloneNode(true);

// Known only to this page: reloading it starts a new conversation.
let conversation = null;

function show(text, kind) {
  const message = document.createElement("div");
  message.className = `message ${kind}`;
  // textContent, never innerHTML: messages must not be able to add markup.
  message.textContent = text;
  log.append(message);
  message.scrollIntoView({ block: "end" });
  return message;
}

function post(url, body) {
  return fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function setBusy(busy) {
  send.disabled = busy;
  reset.disabled = busy;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text || send.disabled) return;

  setBusy(true);
  input.value = "";
  const sent = show(text, "user");
  const waiting = show("Thinking…", "bot waiting");
  let problem = null;
  try {
    const response = await post("/api/chat", { message: text, conversation });
    const data = await response.json();
    if (response.ok) {
      conversation = data.conversation;
      if (data.restarted) {
        sent.before(Object.assign(document.createElement("div"), {
          className: "message info",
          textContent: "Your earlier messages have expired, so this is a new conversation.",
        }));
      }
      waiting.remove();
      show(data.reply, data.urgent ? "bot urgent" : "bot");
    } else {
      problem = data.error;
    }
  } catch {
    problem = "TriageBot could not be reached. Please try again.";
  }
  if (problem) {
    waiting.remove();
    show(problem, "info");
    // Give the text back, unless something new was typed meanwhile.
    if (!input.value) input.value = text;
  }
  setBusy(false);
  input.focus();
});

input.addEventListener("keydown", (event) => {
  // isComposing: Enter is confirming a character in an input method.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

reset.addEventListener("click", async () => {
  const old = conversation;
  conversation = null;
  log.replaceChildren(greeting.cloneNode(true));
  input.focus();
  if (old) {
    try {
      await post("/api/reset", { conversation: old });
    } catch {
      // The server drops it by itself after a while.
    }
  }
});
