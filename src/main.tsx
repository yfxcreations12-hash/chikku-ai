
import React from "react";
import ReactDOM from "react-dom/client";

function App() {
  return (
    <div style={{
      background: "#080808",
      color: "#D4AF75",
      minHeight: "100vh",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
      fontFamily: "Arial"
    }}>
      <h1>CHIKKU AIv1</h1>
      <p>Your Personal AI Assistant</p>
      <p>नमस्ते! मैं Chikku हूँ। आपकी क्या मदद करूँ?</p>
    </div>
  );
}

ReactDOM.createRoot(
  document.getElementById("root")!
).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
