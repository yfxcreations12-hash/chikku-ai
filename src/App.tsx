
import React, { useState } from "react";

export default function App() {
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState<string[]>([]);

  function sendMessage() {
    if (!message.trim()) return;
    setMessages([...messages, message]);
    setMessage("");
  }

  return (
    <div style={{
      background: "#080808",
      color: "#D4AF75",
      minHeight: "100vh",
      padding: "20px",
      fontFamily: "Arial"
    }}>
      <h1>CHIKKU AI</h1>
      <p>Your Personal AI Assistant</p>

      <div style={{ marginTop: "40px" }}>
        {messages.map((m, i) => (
          <p key={i}>You: {m}</p>
        ))}
      </div>

      <div style={{
        position: "fixed",
        bottom: "20px",
        left: "15px",
        right: "15px",
        display: "flex",
        gap: "8px"
      }}>
        <input
          value={message}
          onChange={e => setMessage(e.target.value)}
          placeholder="Chikku se kuch pucho..."
          style={{
            flex: 1,
            padding: "14px",
            borderRadius: "12px"
          }}
        />
        <button onClick={sendMessage}>Send</button>
      </div>
    </div>
  );
}
