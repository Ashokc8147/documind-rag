import { useCallback, useEffect, useRef, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
const TOKEN_KEY = "documind_api_token";

async function request(path, token, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      Authorization: `Bearer ${token}`,
      ...options.headers,
    },
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${response.status}).`);
  }
  return response;
}

function renderCitedText(text) {
  return text.split(/(\[S\d+\])/g).map((part, index) => {
    const citation = part.match(/^\[(S\d+)\]$/);
    return citation ? (
      <a className="inline-citation" href={`#citation-${citation[1]}`} key={`${part}-${index}`}>
        {part}
      </a>
    ) : (
      part
    );
  });
}

function pageLabel(citation) {
  return citation.page_type === "physical"
    ? `Page ${citation.page_number}`
    : `Logical page ${citation.page_number}`;
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) ?? "");
  const [tokenDraft, setTokenDraft] = useState(token);
  const [documents, setDocuments] = useState([]);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [guestMode, setGuestMode] = useState(false);
  const [cloudModels, setCloudModels] = useState(false);
  const chatEnd = useRef(null);
  const fileInput = useRef(null);

  useEffect(() => {
    let cancelled = false;
    async function initializeSession() {
      try {
        const response = await fetch(`${API_BASE}/api/config`);
        if (!response.ok) return;
        const config = await response.json();
        if (cancelled) return;
        setGuestMode(config.guest_sessions_enabled);
        setCloudModels(config.cloud_model_warning);
        if (config.guest_sessions_enabled && !localStorage.getItem(TOKEN_KEY)) {
          const sessionResponse = await fetch(`${API_BASE}/api/session`, { method: "POST" });
          if (!sessionResponse.ok) return;
          const session = await sessionResponse.json();
          if (cancelled) return;
          localStorage.setItem(TOKEN_KEY, session.token);
          setToken(session.token);
          setTokenDraft(session.token);
          setNotice("Private guest workspace ready.");
        }
      } catch {
        // Manual API-token mode remains available when config discovery fails.
      }
    }
    initializeSession();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadDocuments = useCallback(async () => {
    if (!token) {
      setDocuments([]);
      return;
    }
    setLoadingDocs(true);
    try {
      const response = await request("/api/documents", token);
      setDocuments(await response.json());
    } catch (loadError) {
      setError(loadError.message);
    } finally {
      setLoadingDocs(false);
    }
  }, [token]);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  function saveToken(event) {
    event.preventDefault();
    const value = tokenDraft.trim();
    if (!value) {
      localStorage.removeItem(TOKEN_KEY);
      setToken("");
      setError("");
      setNotice("Access token cleared.");
      return;
    }
    localStorage.setItem(TOKEN_KEY, value);
    setToken(value);
    setMessages([]);
    setError("");
    setNotice("Connected. Your token stays in this browser.");
  }

  async function uploadFile(event) {
    event.preventDefault();
    if (!selectedFile || !token) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const body = new FormData();
      body.append("file", selectedFile);
      await request("/api/documents", token, { method: "POST", body });
      setNotice(`${selectedFile.name} is ready to search.`);
      setSelectedFile(null);
      if (fileInput.current) fileInput.current.value = "";
      await loadDocuments();
    } catch (uploadError) {
      setError(uploadError.message);
    } finally {
      setBusy(false);
    }
  }

  async function deleteDocument(documentId) {
    if (!window.confirm("Remove this document and its indexed chunks?")) return;
    setError("");
    try {
      await request(`/api/documents/${encodeURIComponent(documentId)}`, token, {
        method: "DELETE",
      });
      setDocuments((current) => current.filter((document) => document.id !== documentId));
      setMessages((current) =>
        current.map((message) => ({
          ...message,
          citations: (message.citations ?? []).filter(
            (citation) => citation.document_id !== documentId,
          ),
        })),
      );
      setNotice("Document removed.");
    } catch (deleteError) {
      setError(deleteError.message);
    }
  }

  async function askQuestion(event) {
    event.preventDefault();
    const text = question.trim();
    if (!text || !token || busy) return;
    const userMessage = { id: crypto.randomUUID(), role: "user", text, citations: [] };
    const assistantMessage = {
      id: crypto.randomUUID(),
      role: "assistant",
      text: "",
      citations: [],
      streaming: true,
    };
    setMessages((current) => [...current, userMessage, assistantMessage]);
    setQuestion("");
    setBusy(true);
    setError("");
    try {
      const response = await request("/api/ask", token, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, top_k: 5 }),
      });
      if (!response.body) throw new Error("Streaming is unavailable in this browser.");
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let citations = [];
      const updateAssistant = (update) => {
        setMessages((current) =>
          current.map((message) =>
            message.id === assistantMessage.id ? { ...message, ...update } : message,
          ),
        );
      };
      const handleEvent = (line) => {
        if (!line.startsWith("data: ")) return;
        const event = JSON.parse(line.slice(6));
        if (event.type === "token") {
          setMessages((current) =>
            current.map((message) =>
              message.id === assistantMessage.id
                ? { ...message, text: message.text + event.content }
                : message,
            ),
          );
        } else if (event.type === "sources") {
          citations = event.citations;
          updateAssistant({ citations });
        } else if (event.type === "error") {
          throw new Error(event.message);
        }
      };
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value ?? new Uint8Array(), { stream: !done });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (line.trim()) handleEvent(line);
        }
        if (done) break;
      }
      if (buffer.trim()) handleEvent(buffer);
      updateAssistant({ citations, streaming: false });
    } catch (askError) {
      setMessages((current) =>
        current.map((message) =>
          message.id === assistantMessage.id
            ? {
                ...message,
                text: message.text || "The answer could not be completed.",
                streaming: false,
              }
            : message,
        ),
      );
      setError(askError.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="DocuMind home">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
          <span>documind</span>
        </a>
        <div className="topbar-right">
          <span className={`connection-dot ${token ? "online" : ""}`} />
          <span className="connection-label">
            {token ? (guestMode ? "Guest workspace" : "Private workspace") : "Not connected"}
          </span>
          <a className="github-link" href="https://github.com/" target="_blank" rel="noreferrer">
            Built for your docs <span aria-hidden="true">↗</span>
          </a>
        </div>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <div className="sidebar-heading">
            <div>
              <p className="eyebrow">YOUR LIBRARY</p>
              <h1>Documents</h1>
            </div>
            <span className="count-pill">{documents.length}</span>
          </div>

          <form className="token-card" onSubmit={saveToken}>
            <label htmlFor="api-token">
              {guestMode ? "Guest or workspace access token" : "Workspace access token"}
            </label>
            <div className="token-row">
              <input
                autoComplete="off"
                id="api-token"
                onChange={(event) => setTokenDraft(event.target.value)}
                placeholder="Paste your API token"
                type="password"
                value={tokenDraft}
              />
              <button className="token-save" type="submit">
                {token ? "Save" : "Connect"}
              </button>
            </div>
            <p>
              {cloudModels
                ? "Cloud model mode: document text and questions are sent to the configured provider."
                : "Stored in this browser only. Your documents stay private to your account."}
            </p>
          </form>

          <form className="upload-card" onSubmit={uploadFile}>
            <input
              accept=".pdf,.docx,.md,.markdown"
              className="hidden-input"
              onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
              ref={fileInput}
              type="file"
            />
            <button
              className="dropzone"
              disabled={!token || busy}
              onClick={() => fileInput.current?.click()}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                setSelectedFile(event.dataTransfer.files?.[0] ?? null);
              }}
              type="button"
            >
              <span className="upload-icon" aria-hidden="true">
                ↑
              </span>
              <strong>{selectedFile ? selectedFile.name : "Drop a file here"}</strong>
              <span>{selectedFile ? "Ready to add" : "or browse your computer"}</span>
              <small>PDF, DOCX, Markdown · up to 10 MB</small>
            </button>
            <button className="primary-button upload-button" disabled={!selectedFile || !token || busy}>
              {busy && selectedFile ? "Adding document…" : "Add to library"}
              <span aria-hidden="true">→</span>
            </button>
          </form>

          <div className="library-list">
            <div className="list-heading">
              <span>IN YOUR LIBRARY</span>
              <button disabled={loadingDocs || !token} onClick={loadDocuments} title="Refresh">
                ↻
              </button>
            </div>
            {!token ? (
              <div className="empty-library">Connect with your token to view your documents.</div>
            ) : documents.length === 0 ? (
              <div className="empty-library">
                <span className="empty-file" aria-hidden="true">▤</span>
                <span>No documents yet. Add one to start asking.</span>
              </div>
            ) : (
              documents.map((document) => (
                <article className="document-row" id={`doc-${document.id}`} key={document.id}>
                  <span className="file-icon" aria-hidden="true">
                    {document.filename.toLowerCase().endsWith(".pdf") ? "PDF" : "DOC"}
                  </span>
                  <div className="document-info">
                    <strong title={document.filename}>{document.filename}</strong>
                    <span>{document.chunk_count} indexed passages</span>
                  </div>
                  <button
                    aria-label={`Delete ${document.filename}`}
                    className="icon-button delete-button"
                    onClick={() => deleteDocument(document.id)}
                    title="Delete document"
                  >
                    ×
                  </button>
                </article>
              ))
            )}
          </div>
          <div className="sidebar-note">
            <span className="shield-icon" aria-hidden="true">◇</span>
            <span>Your sources are only accessible with your workspace token.</span>
          </div>
        </aside>

        <section className="workspace">
          <div className="workspace-heading">
            <div>
              <p className="eyebrow">DOCUMENT INTELLIGENCE</p>
              <h2>Ask your documents</h2>
              <p className="subheading">
                Get grounded answers with a clear trail back to the source.
              </p>
            </div>
            <div className="grounded-badge">
              <span aria-hidden="true">✳</span> GROUNDED IN YOUR FILES
            </div>
          </div>

          <div className="chat-panel">
            <div className="chat-scroll">
              {messages.length === 0 ? (
                <div className="welcome">
                  <div className="welcome-orbit" aria-hidden="true">
                    <span>✳</span>
                  </div>
                  <p className="eyebrow">A BETTER WAY TO FIND ANSWERS</p>
                  <h3>Your documents,<br />ready to talk.</h3>
                  <p className="welcome-copy">
                    Upload a report, handbook, or set of notes. Ask a question and DocuMind will
                    show you exactly where the answer came from.
                  </p>
                  <div className="suggestion-list">
                    <button onClick={() => setQuestion("What are the key takeaways?")} disabled={!token}>
                      <span>↳</span> What are the key takeaways?
                    </button>
                    <button onClick={() => setQuestion("What dates or deadlines should I know?")} disabled={!token}>
                      <span>◷</span> What dates or deadlines should I know?
                    </button>
                    <button onClick={() => setQuestion("Summarize the main policy changes.")} disabled={!token}>
                      <span>≋</span> Summarize the main policy changes.
                    </button>
                  </div>
                </div>
              ) : (
                <div className="conversation">
                  {messages.map((message) => (
                    <article
                      className={`message ${message.role}`}
                      key={message.id}
                      ref={message.id === messages[messages.length - 1]?.id ? chatEnd : null}
                    >
                      <div className="message-avatar" aria-hidden="true">
                        {message.role === "assistant" ? "✳" : "Y"}
                      </div>
                      <div className="message-body">
                        <div className="message-author">
                          {message.role === "assistant" ? "DocuMind" : "You"}
                          {message.streaming && <span className="typing-indicator"> · thinking</span>}
                        </div>
                        <div className="message-text">
                          {message.text ? renderCitedText(message.text) : <span className="typing-dots">•••</span>}
                          {message.streaming && message.text && <span className="cursor" />}
                        </div>
                        {message.citations?.length > 0 && (
                          <div className="citations">
                            <p className="citation-heading">SOURCES IN YOUR LIBRARY</p>
                            {message.citations.map((citation) => (
                              <article
                                className="citation-card"
                                id={`citation-${citation.id}`}
                                key={`${message.id}-${citation.id}`}
                              >
                                <span className="citation-id">{citation.id}</span>
                                <div>
                                  <a
                                    className="citation-file"
                                    href={`#doc-${citation.document_id}`}
                                    title="Jump to this document in your library"
                                  >
                                    {citation.filename}
                                  </a>
                                  <span className="citation-page">{pageLabel(citation)}</span>
                                  <p>{citation.excerpt}</p>
                                </div>
                                <a
                                  aria-label={`Jump to ${citation.filename} in library`}
                                  className="citation-open"
                                  href={`#doc-${citation.document_id}`}
                                  title="Open document in library"
                                >
                                  ↗
                                </a>
                              </article>
                            ))}
                          </div>
                        )}
                      </div>
                    </article>
                  ))}
                  <div ref={chatEnd} />
                </div>
              )}
            </div>

            {notice && <div className="notice" role="status">{notice}</div>}
            {error && <div className="error-banner" role="alert">{error}</div>}

            <form className="composer" onSubmit={askQuestion}>
              <textarea
                aria-label="Ask a question about your documents"
                disabled={!token || busy}
                maxLength={2000}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    event.currentTarget.form?.requestSubmit();
                  }
                }}
                placeholder={token ? "Ask a question about your documents…" : "Connect your workspace token to begin…"}
                rows={1}
                value={question}
              />
              <div className="composer-footer">
                <span><kbd>Enter</kbd> to send · <kbd>Shift + Enter</kbd> for a new line</span>
                <button className="send-button" disabled={!question.trim() || !token || busy} type="submit">
                  <span>{busy ? "Working" : "Ask"}</span>
                  <span aria-hidden="true">↑</span>
                </button>
              </div>
            </form>
            <p className="disclaimer">
              Answers are generated from your indexed files. Always verify important details against the source.
            </p>
          </div>
        </section>
      </main>
      <footer className="footer">
        <span>DOCUMIND <span className="footer-dot">·</span> PRIVATE DOCUMENT Q&A</span>
        <span>Answers cite your files. No source, no answer.</span>
      </footer>
    </div>
  );
}
