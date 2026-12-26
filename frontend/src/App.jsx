import { useCallback, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import {
  AlertCircle,
  Check,
  Clock,
  Coffee,
  Copy,
  CreditCard,
  Menu,
  Moon,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Sun,
  User,
  Utensils,
  Wifi,
  X,
} from "lucide-react";
import "./App.css";

const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const MAX_CHARS = 500;

const QUICK_TOPICS = [
  {
    icon: Clock,
    title: "Cafeteria Hours",
    desc: "Weekday, Saturday & peak lunch times",
    prompt: "What are the cafeteria operating hours and peak lunch period?",
  },
  {
    icon: Utensils,
    title: "Meals Under RM 7",
    desc: "Budget-friendly local food & snacks",
    prompt: "What food and drinks can I get for RM 7 or less?",
  },
  {
    icon: Coffee,
    title: "Drinks & Cafe Bites",
    desc: "Coffee, tea, wraps & sandwiches",
    prompt: "Show me the full menu for Stall 2 and Stall 3 with RM prices.",
  },
  {
    icon: CreditCard,
    title: "Ordering & Payment",
    desc: "Counter steps, DuitNow QR & S Pay Global",
    prompt: "How do I order food and what payment methods are accepted?",
  },
];

const SIDEBAR_SHORTCUTS = [
  { icon: Utensils, label: "Stall 1: Rice & Noodles", prompt: "What is on the menu at Stall 1?" },
  { icon: Coffee, label: "Stall 3: Drinks & Coffee", prompt: "List all beverages and prices at Stall 3." },
  { icon: Wifi, label: "Wi-Fi & Cafe Services", prompt: "What services and facilities are available in the cafe?" },
  { icon: AlertCircle, label: "Check Live Stock (Limit)", prompt: "Is Nasi Lemak Ayam sold out right now?" },
];

function formatTime(date = new Date()) {
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("uts-cafe-theme") || "light");
  const [copiedId, setCopiedId] = useState(null);
  const [health, setHealth] = useState({ status: "checking", model: "" });

  const abortRef = useRef(null);
  const endRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("uts-cafe-theme", theme);
  }, [theme]);

  const checkHealth = useCallback(async () => {
    setHealth((prev) => ({ ...prev, status: "checking" }));
    try {
      const res = await fetch(`${API_URL}/health`, { method: "GET" });
      if (!res.ok) throw new Error("Unhealthy");
      const data = await res.json();
      setHealth({
        status: data.status === "ok" ? "online" : "degraded",
        model: data.model || "",
      });
    } catch {
      setHealth({ status: "offline", model: "" });
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [input]);

  function stopStreaming() {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsStreaming(false);
  }

  function handleNewChat() {
    stopStreaming();
    setMessages([]);
    setInput("");
    setSidebarOpen(false);
    textareaRef.current?.focus();
  }

  async function handleCopy(id, text) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Clipboard API unavailable
    }
  }

  async function sendMessage(rawText) {
    const text = (rawText ?? input).trim();
    if (!text || isStreaming) return;

    setInput("");
    setSidebarOpen(false);

    const history = messages
      .filter((m) => !m.isError && m.content.trim())
      .slice(-6)
      .map(({ role, content }) => ({ role, content }));

    const userMsg = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
      timestamp: formatTime(),
    };

    const botId = `a-${Date.now()}`;
    const botPlaceholder = {
      id: botId,
      role: "assistant",
      content: "",
      timestamp: formatTime(),
      promptUsed: text,
    };

    setMessages((prev) => [...prev, userMsg, botPlaceholder]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
        signal: controller.signal,
      });

      if (!res.ok) {
        let detail = `Server returned HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          detail = errJson?.error?.message || errJson?.detail || detail;
        } catch {
          // keep fallback
        }
        throw new Error(detail);
      }

      if (!res.body) {
        throw new Error("Streaming is not supported in this browser.");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let accumulated = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          const line = rawEvent.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;

          let payload;
          try {
            payload = JSON.parse(line.slice(6));
          } catch {
            continue;
          }

          if (payload.type === "token" && payload.content) {
            accumulated += payload.content;
            setMessages((prev) =>
              prev.map((m) => (m.id === botId ? { ...m, content: accumulated } : m))
            );
          } else if (payload.type === "error") {
            throw new Error(payload.message || "Error while generating response.");
          }
        }
      }

      if (!accumulated.trim()) {
        throw new Error("No response received from the assistant. Please try again.");
      }
    } catch (err) {
      if (err?.name === "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId && !m.content.trim()
              ? { ...m, content: "_Generation stopped._", isError: false }
              : m
          )
        );
      } else {
        const friendly =
          err?.message || "Cannot reach the UTS Cafe API right now. Please try again.";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === botId
              ? { ...m, content: friendly, isError: true }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  const statusLabel =
    health.status === "online"
      ? "API Online"
      : health.status === "degraded"
      ? "Degraded"
      : health.status === "offline"
      ? "API Offline"
      : "Checking...";

  return (
    <div className="workspace">
      {/* Mobile Sidebar Backdrop */}
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar */}
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <Coffee size={20} />
            </div>
            <div className="brand-text">
              <span className="brand-title">UTS Cafe AI</span>
              <span className="brand-sub">MTM 3453 Assistant</span>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <button
          type="button"
          className="new-chat-btn"
          onClick={handleNewChat}
        >
          <Plus size={17} />
          <span>New Conversation</span>
        </button>

        <div className="sidebar-section">
          <div className="section-label">Quick Topics</div>
          <nav className="shortcut-list">
            {SIDEBAR_SHORTCUTS.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.label}
                  type="button"
                  className="shortcut-item"
                  disabled={isStreaming}
                  onClick={() => sendMessage(item.prompt)}
                >
                  <Icon size={16} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="sidebar-info-card">
          <div className="info-card-title">Quick Reference</div>
          <div className="info-row">
            <span>Mon–Fri</span>
            <strong>7:30 AM – 6:00 PM</strong>
          </div>
          <div className="info-row">
            <span>Saturday</span>
            <strong>8:00 AM – 2:00 PM</strong>
          </div>
          <div className="info-row">
            <span>Payments</span>
            <strong>Cash · DuitNow · S Pay</strong>
          </div>
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className={`status-pill ${health.status}`}
            onClick={checkHealth}
            title="Click to re-check backend status"
          >
            <span className="status-dot" />
            <span className="status-text">{statusLabel}</span>
            <RefreshCw size={13} />
          </button>
          <p className="footer-note">
            Static campus reference only. No live stock or order placement.
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <Menu size={20} />
            </button>
            <div>
              <h1 className="topbar-title">UTS Campus Cafe & Cafeteria Assistant</h1>
              <p className="topbar-sub">
                University of Technology Sarawak · Student Centre Ground Floor
              </p>
            </div>
          </div>

          <div className="topbar-actions">
            <button
              type="button"
              className="icon-btn"
              onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
              title={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
              aria-label="Toggle theme"
            >
              {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
            </button>
            {messages.length > 0 && (
              <button
                type="button"
                className="clear-btn"
                onClick={handleNewChat}
                disabled={isStreaming}
              >
                <RotateCcw size={15} />
                <span>Clear</span>
              </button>
            )}
          </div>
        </header>

        <main className="chat-scroll">
          {messages.length === 0 ? (
            <section className="welcome-view">
              <div className="welcome-badge">
                <Sparkles size={14} />
                <span>Grounded Campus Food & Services AI</span>
              </div>
              <h2 className="welcome-heading">What would you like to know about the UTS Cafe?</h2>
              <p className="welcome-desc">
                Ask about stall menus, Malaysian Ringgit prices, cafeteria opening hours,
                ordering steps, payment methods, or seating and Wi-Fi services.
              </p>

              <div className="prompt-grid">
                {QUICK_TOPICS.map((topic) => {
                  const Icon = topic.icon;
                  return (
                    <button
                      key={topic.title}
                      type="button"
                      className="prompt-card"
                      onClick={() => sendMessage(topic.prompt)}
                    >
                      <div className="prompt-card-icon">
                        <Icon size={18} />
                      </div>
                      <div className="prompt-card-body">
                        <span className="prompt-card-title">{topic.title}</span>
                        <span className="prompt-card-desc">{topic.desc}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          ) : (
            <div className="message-lane">
              {messages.map((msg, idx) => {
                const isLast = idx === messages.length - 1;
                const isTyping = isStreaming && isLast && msg.role === "assistant";
                return (
                  <article
                    key={msg.id}
                    className={`message-row ${msg.role} ${msg.isError ? "is-error" : ""}`}
                  >
                    <div className={`avatar ${msg.role}`}>
                      {msg.role === "user" ? <User size={16} /> : <Coffee size={16} />}
                    </div>

                    <div className="message-content-wrap">
                      <div className="message-meta">
                        <span className="sender-name">
                          {msg.role === "user" ? "You" : "UTS Cafe Assistant"}
                        </span>
                        <span className="message-time">{msg.timestamp}</span>
                      </div>

                      <div className="message-body">
                        {msg.role === "assistant" ? (
                          msg.isError ? (
                            <div className="error-box">
                              <AlertCircle size={16} />
                              <div>
                                <p>{msg.content}</p>
                                {msg.promptUsed && (
                                  <button
                                    type="button"
                                    className="retry-btn"
                                    onClick={() => sendMessage(msg.promptUsed)}
                                  >
                                    <RefreshCw size={13} />
                                    Retry
                                  </button>
                                )}
                              </div>
                            </div>
                          ) : msg.content ? (
                            <div className={isTyping ? "markdown-stream streaming" : "markdown-stream"}>
                              <Markdown>{msg.content}</Markdown>
                            </div>
                          ) : (
                            <div className="thinking-dots">
                              <span />
                              <span />
                              <span />
                            </div>
                          )
                        ) : (
                          <p className="user-text">{msg.content}</p>
                        )}
                      </div>

                      {msg.role === "assistant" && msg.content && !msg.isError && !isTyping && (
                        <div className="message-actions">
                          <button
                            type="button"
                            className="action-btn"
                            onClick={() => handleCopy(msg.id, msg.content)}
                            title="Copy response"
                          >
                            {copiedId === msg.id ? <Check size={13} /> : <Copy size={13} />}
                            <span>{copiedId === msg.id ? "Copied" : "Copy"}</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </article>
                );
              })}
              <div ref={endRef} />
            </div>
          )}
        </main>

        {/* Bottom Composer */}
        <footer className="composer-area">
          <div className="composer-inner">
            <div className="composer-box">
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                maxLength={MAX_CHARS}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask about menu items, RM prices, hours, or ordering steps..."
                disabled={isStreaming}
              />
              <div className="composer-controls">
                <span className="char-count">
                  {input.length}/{MAX_CHARS}
                </span>
                {isStreaming ? (
                  <button
                    type="button"
                    className="send-btn stop"
                    onClick={stopStreaming}
                    title="Stop generating"
                  >
                    <Square size={14} fill="currentColor" />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="send-btn"
                    onClick={() => sendMessage()}
                    disabled={!input.trim()}
                    title="Send message"
                  >
                    <Send size={15} />
                  </button>
                )}
              </div>
            </div>
            <p className="composer-disclaimer">
              Press <strong>Enter</strong> to send · <strong>Shift + Enter</strong> for new line ·
              Verify live stall availability directly at the counter.
            </p>
          </div>
        </footer>
      </div>
    </div>
  );
}